"""Name an existing web-created L4 in Google Colab CLI 0.8.1's local session store."""

import argparse

from colab_cli.common import SessionState, _apply_proxy_info, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoint", help="Exact L4 endpoint from colab sessions")
    parser.add_argument("--name", default="olmo-l4")
    args = parser.parse_args()
    assignments = state.client.list_assignments()
    active = {a.endpoint: a for a in assignments}
    a = active.get(args.endpoint)
    if a is None or a.accelerator.value != "L4":
        parser.error("Expected an existing L4 listed by the signed-in Colab account")
    saved = state.store.get(args.name)
    if saved and saved.endpoint != args.endpoint:
        parser.error("That name is already assigned. Use a different --name.")
    if not saved:
        saved = SessionState(
            name=args.name,
            token="",
            url="",
            endpoint=a.endpoint,
            variant=a.variant.name,
            accelerator=a.accelerator.value,
            machine_shape=a.machine_shape.name,
        )
    _apply_proxy_info(saved, a.runtime_proxy_info)
    state.store.add(saved)
    print("Local Colab session", saved.name, saved.accelerator)


if __name__ == "__main__":
    main()
