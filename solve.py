"""Compatibility entry point for the original single-board command."""

from sudoku_flm.solve import main

if __name__ == "__main__":
    raise SystemExit(main())
