"""Command-line helpers shared by the ``sieve-*`` entry points."""

import argparse

from src import __version__


def add_version_argument(parser: argparse.ArgumentParser) -> None:
    """Add ``--version``, which prints the bare release number and exits.

    The bare number, without the program name, is what the Nextflow modules record in
    ``versions.yml``.
    """
    parser.add_argument('--version', action='version', version=__version__)
