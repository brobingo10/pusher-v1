"""Shared checkpoint I/O. This filename is also pinned by the recursive trainer."""
import json
import torch


def save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    from experiments.train_cartesian import main
    main()
