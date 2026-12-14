"""Multi-turn local chat and same-context comparisons for the two saved HH runs."""

import argparse
import math
import sys
from pathlib import Path

import torch

from .models.policies import DEFAULTS, POLICIES, Policies
from .review.blind import first_turn

HELP = f"""Type a message to continue the conversation.
/compare TEXT  Compare all policies on this message without changing the chat.
/compare       Replay the last question with its original history and seed.
/use POLICY    Switch policies and start a fresh conversation.
/reset         Clear the current conversation.
/quit          Quit. Ctrl-D also exits.
Policies       {", ".join(POLICIES)}"""


def transcript(history, message):
    return (
        "".join(
            f"Human: {question}\n\nAssistant: {answer}\n\n"
            for question, answer in history
        )
        + f"Human: {message}\n\nAssistant:"
    )


def parse_policies(value):
    if value == "all":
        return POLICIES
    names = tuple(name.strip() for name in value.split(","))
    if len(set(names)) != len(names) or any(name not in POLICIES for name in names):
        raise argparse.ArgumentTypeError(
            "Choose 'all' or distinct names from " + ", ".join(POLICIES)
        )
    return names


@torch.no_grad()
def reply(model, ids, args, seed):
    inputs = torch.tensor([ids], device=model.device)
    generation = {"do_sample": args.temperature > 0}
    if args.temperature > 0:
        torch.manual_seed(seed)
        generation.update(temperature=args.temperature, top_k=0, top_p=args.top_p)
    result = model.base.generate(
        input_ids=inputs,
        attention_mask=torch.ones_like(inputs),
        max_new_tokens=args.max_new_tokens,
        use_cache=True,
        suppress_tokens=model.suppress,
        eos_token_id=model.eos,
        pad_token_id=model.tok.pad_token_id,
        stop_strings=["\nHuman:", "\nAssistant:"],
        tokenizer=model.tok,
        **generation,
    )
    new = result[0, len(ids) :].tolist()
    answer = first_turn(model.tok.decode(new, skip_special_tokens=True))
    return answer, len(new) == args.max_new_tokens and new[-1] != model.eos


class Chat:
    def __init__(self, bank, args):
        self.bank = bank
        self.args = args
        self.policy = args.policy
        self.history = []
        self.warned = False

    def ask(self, message, compare=(), replay=False):
        history = self.history
        if replay:
            if not history:
                raise ValueError("Ask a question first or use /compare TEXT.")
            history = history[:-1]
            message = self.history[-1][0]
        text = transcript(history, message)
        model = self.bank.model
        ids = model.tok.encode(text, add_special_tokens=False)
        if (
            len(ids) + self.args.max_new_tokens
            > model.base.config.max_position_embeddings
        ):
            raise ValueError(
                "Context limit reached. Use /reset or shorten the message."
            )
        if len(ids) > self.bank.manifest["config"]["context"] and not self.warned:
            print(
                "This prompt exceeds the training context. Keeping the full conversation.",
                file=sys.stderr,
            )
            self.warned = True
        seed = self.args.seed + len(history)
        for name in compare or (self.policy,):
            print(f"[{name}] ", end="", flush=True)
            answer, capped = reply(self.bank.use(name), ids, self.args, seed)
            print(answer or "(empty reply)", flush=True)
            if capped:
                print(f"[{name}] Reached the token limit.", file=sys.stderr)
            if not compare and answer:
                self.history.append((message, answer))

    def handle(self, line):
        line = line.strip()
        if not line:
            return
        if not line.startswith("/"):
            self.ask(line)
            return
        cmd, _, arg = line.partition(" ")
        arg = arg.strip()
        if cmd in ("/quit", "/exit"):
            return True
        if cmd == "/help":
            print(HELP)
        elif cmd == "/compare":
            self.ask(arg, POLICIES, replay=not arg)
        elif cmd in ("/reset", "/clear", "/use"):
            if cmd == "/use":
                if arg not in POLICIES:
                    raise ValueError("Choose " + ", ".join(POLICIES))
                self.policy = arg
            self.history.clear()
            self.warned = False
            print(f"New conversation with {self.policy}.", file=sys.stderr)
        else:
            raise ValueError("Unknown command. Type /help.")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-m", "--size", choices=DEFAULTS, default="3b", help="Model size (%(default)s)"
    )
    parser.add_argument("--run", type=Path, help="Use a saved comparison at this size")
    parser.add_argument(
        "--device",
        choices=("auto", "mps", "cpu", "cuda"),
        default="auto",
        help="Auto prefers CUDA, then Apple MPS, then CPU",
    )
    parser.add_argument("-p", "--prompt", help="One message, then exit")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--policy", choices=POLICIES, default="sft", help="Policy to chat with (%(default)s)"
    )
    mode.add_argument(
        "--compare",
        type=parse_policies,
        metavar="LIST",
        help="With -p, supply a comma-separated list or all",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=96, help="Reply length limit (%(default)s)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="Sampling seed; each turn adds the number of earlier turns (%(default)s)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature; 0 for greedy generation (%(default)s)",
    )
    parser.add_argument(
        "--top-p", type=float, default=0.9, help="Nucleus sampling mass (%(default)s)"
    )
    args = parser.parse_args()
    if args.prompt is not None and not args.prompt.strip():
        parser.error("Provide a nonempty prompt.")
    if args.compare and not args.prompt:
        parser.error("--compare needs -p. In interactive mode use /compare.")
    if (
        args.max_new_tokens < 1
        or not 0 < args.top_p <= 1
        or not math.isfinite(args.temperature)
        or args.temperature < 0
    ):
        parser.error(
            "Choose a positive token limit, top-p in (0,1] and a finite nonnegative temperature."
        )
    print(f"Opening {args.size} locally…", file=sys.stderr)
    bank = Policies(args.size, args.device, args.run)
    chat = Chat(bank, args)
    if args.prompt:
        try:
            chat.ask(args.prompt.strip(), args.compare)
        except ValueError as exc:
            parser.error(str(exc))
        return
    terminal = sys.stdin.isatty()
    if terminal:
        try:
            import readline  # noqa: F401
        except ImportError:
            pass
        print(
            f"{bank.manifest['model']} · {bank.model.device} · history on, in memory only\n{HELP}",
            file=sys.stderr,
        )
    while True:
        try:
            if chat.handle(input(f"{chat.policy} > " if terminal else "")):
                return
        except EOFError:
            return
        except ValueError as exc:
            print(exc, file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(file=sys.stderr)
