import os
import re

ROOT = os.path.normcase(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FRAME = re.compile(r'^\s+File "(.+?)", line (\d+), in (.+)$')
START = "Traceback (most recent call last):"


def where(trace):
	first = trace.split(START)[1] if START in trace else trace
	frames, kind = [], ""
	for line in first.splitlines():
		m = FRAME.match(line)
		if m:
			frames.append(m.groups())
			kind = ""
		elif frames and not kind and line.strip() and not line[0].isspace():
			kind = line.split(":")[0].strip()
	own = [(os.path.relpath(p, ROOT).replace("\\", "/"), n, f) for p, n, f in frames if os.path.normcase(os.path.abspath(p)).startswith(ROOT + os.sep)]
	spots = " → ".join(f"{p}:{n} in {f}" for p, n, f in own[-2:])
	return " · ".join(x for x in (kind, spots) if x)
