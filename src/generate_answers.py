"""Generate FinanceBench answers from the shared prompt and saved retrieval."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

from src.build_faiss_index import iter_chunks, load_config, resolve_repo_root, sha256_file
from src.retrieval_utils import load_eval_questions, validate_retrieval_file

RAG_SYSTEMS = ("B", "C1", "C2", "B_wrongctx", "C1_oracle")


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def load_prompt(path):
    markdown = path.read_text(encoding="utf-8")
    _, base, retrieved, _ = markdown.split("\n## ")
    base = base.split("\n", 1)[1].strip()
    _, _, context = retrieved.partition("\n\n")
    context = context.split("\n\n", 1)[1].strip()
    if not base or context.count("{context_block}") != 1:
        raise ValueError(f"Invalid shared prompt in {path}")
    return base, context


def build_messages(prompt, question, chunk_ids, texts):
    base, context = prompt
    if chunk_ids:
        excerpts = "\n\n".join(
            f"Excerpt {rank}:\n{texts[chunk_id]}"
            for rank, chunk_id in enumerate(chunk_ids, start=1)
        )
        base += "\n\n" + context.replace("{context_block}", excerpts)
    return [{"role": "system", "content": base}, {"role": "user", "content": question}]


def load_corpus(root, config):
    chunks_path = root / config["documents"]["chunks_path"]
    manifest_path = root / config["retrieval"]["manifest_path"]
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if sha256_file(chunks_path) != manifest["chunks_sha256"]:
            raise ValueError(f"{chunks_path} does not match the index manifest checksum")
    return iter_chunks(chunks_path)


def load_contexts(root, config, system, question_ids, chunks):
    if system == "A":
        return {qid: [] for qid in question_ids}

    path = root / config["output_paths"]["retrieval"].format(system=system)
    validate_retrieval_file(
        path, question_ids, chunks, system, config["retrieval"]["top_k"],
        score_bounds=None,
    )
    return {
        row["question_id"]: [chunk["chunk_id"] for chunk in row["top_chunks"]]
        for row in read_jsonl(path)
    }


def validate_answer_rows(rows, path, system, contexts, *, complete=True):
    seen = set()
    for row in rows:
        qid = row["question_id"]
        if (
            qid in seen
            or qid not in contexts
            or row["system"] != system
            or row["chunk_ids"] != contexts[qid]
            or not isinstance(row["answer"], str)
            or not row["answer"].strip()
        ):
            raise ValueError(f"{path}: invalid answer row for {qid!r}")
        seen.add(qid)
    if complete and seen != contexts.keys():
        raise ValueError(f"{path}: missing {len(contexts.keys() - seen)} answers")


def generate_answer(client, settings, messages):
    response = client.chat.completions.create(
        messages=messages,
        model=settings["model"],
        temperature=settings["temperature"],
        reasoning_effort=settings["reasoning_effort"],
        max_completion_tokens=settings["max_completion_tokens"],
        include_reasoning=settings["include_reasoning"],
    )
    if not response.choices or response.choices[0].finish_reason != "stop":
        raise ValueError("Incomplete model response")
    answer = (response.choices[0].message.content or "").strip()
    if not answer:
        raise ValueError("Empty model response")
    return answer


def checkpoint_path(output):
    return output.parent / ".answer-checkpoints" / f"{output.stem}.json"


def request_fingerprint(settings, requests):
    digest = hashlib.sha256()
    digest.update(json.dumps(settings, sort_keys=True).encode("utf-8"))
    for request in requests:
        digest.update(b"\n")
        digest.update(json.dumps(request, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def load_checkpoint(path, fingerprint, requests, system, contexts):
    if not path.exists():
        return []
    state = json.loads(path.read_text(encoding="utf-8"))
    if state["fingerprint"] != fingerprint:
        raise ValueError(f"{path}: checkpoint inputs differ from this run")
    rows = state["answers"]
    validate_answer_rows(rows, path, system, contexts, complete=False)
    expected_prefix = [qid for qid, _, _ in requests[:len(rows)]]
    if [row["question_id"] for row in rows] != expected_prefix:
        raise ValueError(f"{path}: checkpoint questions are out of order")
    return rows


def write_atomically(path, content, *, replace):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            with handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            if replace:
                temporary.replace(path)
            else:
                os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def build_requests(prompt, questions, contexts, texts):
    requests = []
    for question in questions:
        qid = question["question_id"]
        chunk_ids = contexts[qid]
        messages = build_messages(prompt, question["question"], chunk_ids, texts)
        requests.append((qid, chunk_ids, messages))
    return requests


def request_answer(client, settings, system, qid, messages):
    try:
        return generate_answer(client, settings, messages)
    except Exception as error:
        raise RuntimeError(f"{system} {qid}: {error}") from error


def run_system(client, settings, prompt, questions, system, contexts, texts, output=None):
    requests = build_requests(prompt, questions, contexts, texts)
    if output is None:
        for qid, _, messages in requests:
            answer = request_answer(client, settings, system, qid, messages)
            print(f"{system} {qid}: {answer}")
        return

    # Checkpoint locking is only needed for runs that write answer files.
    import fcntl

    checkpoint = checkpoint_path(output)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"{system}: another generation process is running") from error

        if output.exists():
            validate_answer_rows(read_jsonl(output), output, system, contexts)
            print(f"{system}: validated {len(contexts)} existing answers")
            return

        fingerprint = request_fingerprint(settings, requests)
        rows = load_checkpoint(checkpoint, fingerprint, requests, system, contexts)
        if rows:
            print(f"{system}: resuming with {len(rows)}/{len(requests)} answers saved", flush=True)
        for qid, chunk_ids, messages in requests[len(rows):]:
            answer = request_answer(client, settings, system, qid, messages)
            rows.append(dict(question_id=qid, system=system, answer=answer, chunk_ids=chunk_ids))
            state = dict(fingerprint=fingerprint, answers=rows)
            write_atomically(checkpoint, json.dumps(state, ensure_ascii=False), replace=True)
            if len(rows) % 10 == 0 or len(rows) == len(requests):
                print(f"{system}: {len(rows)}/{len(requests)} answers saved", flush=True)

        validate_answer_rows(rows, output, system, contexts)
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        write_atomically(output, content, replace=False)
        checkpoint.unlink()
        print(f"Wrote {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=("A", *RAG_SYSTEMS), action="append",
                        help="Repeat to select systems. Defaults to B, C1, C2, B_wrongctx and C1_oracle.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true",
                      help="Validate inputs and any existing answers without calling Groq.")
    mode.add_argument("--sample", type=int, metavar="N",
                      help="Generate the first N questions per system and print the answers.")
    args = parser.parse_args(argv)

    try:
        root = resolve_repo_root()
        config = load_config(root)
        settings = config["generator"]
        if settings["provider"] != "GroqCloud" or settings["temperature"] != 0.0:
            raise ValueError("The experiment requires GroqCloud at temperature 0.0")
        prompt = load_prompt(root / settings["prompt_file"])
        questions = load_eval_questions(root)
        question_ids = [row["question_id"] for row in questions]
        if len(question_ids) != config["evaluation"]["question_count"]:
            raise ValueError("Evaluation question count does not match the config")
        if args.sample is not None and not 1 <= args.sample <= len(questions):
            raise ValueError(f"Sample size must be between 1 and {len(questions)}")
        defaults = ("A", *RAG_SYSTEMS) if args.check else RAG_SYSTEMS
        systems = tuple(dict.fromkeys(args.system or defaults))
        chunks = load_corpus(root, config) if any(system != "A" for system in systems) else []
        texts = {row["chunk_id"]: row["text"] for row in chunks}

        tasks = []
        failed = False
        for system in systems:
            try:
                contexts = load_contexts(root, config, system, question_ids, chunks)
                output = root / config["output_paths"]["answers"].format(system=system)
                if output.exists() and args.sample is None:
                    validate_answer_rows(read_jsonl(output), output, system, contexts)
                    print(f"{system}: validated {len(contexts)} existing answers")
                elif args.check:
                    checkpoint = checkpoint_path(output)
                    if checkpoint.exists():
                        requests = build_requests(prompt, questions, contexts, texts)
                        fingerprint = request_fingerprint(settings, requests)
                        rows = load_checkpoint(checkpoint, fingerprint, requests, system, contexts)
                        print(f"{system}: {len(rows)}/{len(contexts)} answers saved in checkpoint")
                    else:
                        print(f"{system}: validated input for {len(contexts)} questions; answers pending")
                else:
                    tasks.append((system, contexts, output))
            except (OSError, ValueError, AssertionError, KeyError) as error:
                print(f"{system}: {error}", file=sys.stderr)
                failed = True

        if tasks:
            if not os.environ.get("GROQ_API_KEY"):
                raise ValueError("Set GROQ_API_KEY in the environment before generating answers")
            from groq import Groq

            with Groq(max_retries=4, timeout=60.0) as client:
                for system, contexts, output in tasks:
                    run_system(
                        client, settings, prompt, questions[:args.sample], system, contexts,
                        texts, output if args.sample is None else None,
                    )
        return int(failed)
    except KeyboardInterrupt:
        print("Interrupted. Run the same command to resume from saved answers.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"Generation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
