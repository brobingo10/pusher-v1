"""Parent-only site budgets. This module is also used by the lightweight CLI."""

import argparse
from numbers import Integral

LEGACY_SITES = 48
PARENT_COPIES = 4
VRAM_FRACTION = 0.85


def positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"Expected a positive integer for {name}")
    return int(value)


def parse_sites(value):
    if value == "auto":
        return value
    try:
        return positive(int(value), "site budget")
    except ValueError as error:
        raise argparse.ArgumentTypeError("choose auto or a positive integer site budget") from error


def add_site_option(parser, default=LEGACY_SITES):
    parser.add_argument(
        "--max-sites",
        type=parse_sites,
        default=default,
        metavar="N|auto",
        help=f"generation cell site limit (default {default}, {LEGACY_SITES} reproduces v1.3)",
    )


def site_limit(n, max_sites, parent_copies=PARENT_COPIES):
    """Return the requested generation limit before physical resource constraints."""
    n = positive(n, "parent sites")
    copies = positive(parent_copies, "parent copies")
    if isinstance(max_sites, str) and max_sites == "auto":
        return max(LEGACY_SITES, n * copies)
    return positive(max_sites, "site budget")
