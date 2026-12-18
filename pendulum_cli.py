import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from cli.app import main

if __name__ == "__main__":
	sys.exit(main())
