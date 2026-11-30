import sys


if __name__ == '__main__':
    first = sys.argv[1] if len(sys.argv) > 1 else ''
    if first in ('-h', '--help') or not first.startswith('-'):
        from solar_workflow import run_from_cli, train

        run_from_cli(train)
    else:
        from train_legacy import main

        main()
