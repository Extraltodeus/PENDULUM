import os
import re
import unicodedata
from collections import Counter
from datetime import datetime

SIDES = ("plus", "minus")
TOKEN = re.compile(r"\d+|[^\W\d_]+")
CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")
EXIF_IFD, EXIF_TAKEN, EXIF_SUBSEC = 0x8769, 36867, 37521
OLDEST = 10 ** 9 * 631152000
PAST = 60


def other(side):
	return "minus" if side == "plus" else "plus"


def same_path(path):
	return os.path.normcase(os.path.abspath(path))


def text_of(name):
	return unicodedata.normalize("NFC", name)


def natural(path):
	name = text_of(os.path.basename(path)).casefold()
	parts = [(0, int(p), "") if p.isdigit() and p.isdecimal() else (1, 0, p) for p in re.split(r"(\d+)", name) if p]
	return parts, same_path(path)


def tokens(path):
	stem = CAMEL.sub(" ", text_of(os.path.splitext(os.path.basename(path))[0]))
	return tuple(str(int(t)) if t.isdecimal() else t.casefold() for t in TOKEN.findall(stem))


def markers(mine, others):
	if not mine:
		return set()
	return set.intersection(*(set(t) for t in mine)) - {w for t in others for w in t}


def name_keys(plus, minus):
	base = lambda p: text_of(os.path.basename(p)).casefold()
	yield {p: base(p) for p in plus}, {m: base(m) for m in minus}
	stem = lambda p: text_of(os.path.splitext(os.path.basename(p))[0]).casefold().strip()
	yield {p: stem(p) for p in plus}, {m: stem(m) for m in minus}
	tp, tm = {p: tokens(p) for p in plus}, {m: tokens(m) for m in minus}
	mp, mm = markers(list(tp.values()), list(tm.values())), markers(list(tm.values()), list(tp.values()))
	yield {p: tuple(w for w in t if w not in mp) for p, t in tp.items()}, {m: tuple(w for w in t if w not in mm) for m, t in tm.items()}


def by_names(plus, minus):
	pairs, free_p, free_m = [], list(plus), list(minus)
	for keys_p, keys_m in name_keys(plus, minus):
		once_p, once_m = Counter(keys_p[p] for p in free_p), Counter(keys_m[m] for m in free_m)
		found = {keys_m[m]: m for m in free_m if keys_m[m] and once_m[keys_m[m]] == 1}
		got = [(p, found[keys_p[p]]) for p in free_p if once_p[keys_p[p]] == 1 and keys_p[p] in found]
		pairs += got
		used = {x for pair in got for x in (("plus", pair[0]), ("minus", pair[1]))}
		free_p = [p for p in free_p if ("plus", p) not in used]
		free_m = [m for m in free_m if ("minus", m) not in used]
	return sorted(pairs, key=lambda pair: natural(pair[0])), free_p, free_m


def taken_at(path):
	try:
		from PIL import Image

		with Image.open(path) as im:
			exif = im.getexif().get_ifd(EXIF_IFD)
		when = datetime.strptime(str(exif.get(EXIF_TAKEN) or "").strip("\0 "), "%Y:%m:%d %H:%M:%S")
		sub = re.sub(r"\D", "", str(exif.get(EXIF_SUBSEC) or ""))[:9]
	except Exception:
		return None
	seconds = int((when - datetime(1970, 1, 1)).total_seconds())
	return seconds * 10 ** 9 + int(sub.ljust(9, "0") if sub else 0)


def file_date(path):
	try:
		st = os.stat(path)
	except OSError:
		return None
	born = getattr(st, "st_birthtime_ns", None)
	if born is None and os.name == "nt":
		born = st.st_ctime_ns
	dates = [d for d in (st.st_mtime_ns, born) if d is not None]
	return min([d for d in dates if d > OLDEST] or dates)


def dates(paths):
	here = [p for p in paths if os.path.isfile(p)]
	taken = {p: taken_at(p) for p in here}
	if here and all(v is not None for v in taken.values()):
		return taken, "taken"
	return {p: file_date(p) for p in here}, "file"


def by_date(paths):
	at, _source = dates(paths)
	return sorted(paths, key=lambda p: (at.get(p) is None, at.get(p) or 0, natural(p)))


def rank(plus, minus):
	n = min(len(plus), len(minus))
	return list(zip(plus[:n], minus[:n])), plus[n:], minus[n:]


def arrange(plus, minus, mode="auto"):
	named, free_p, free_m = by_names(plus, minus) if mode != "date" else ([], list(plus), list(minus))
	if mode == "auto" and 2 * len(named) <= min(len(plus), len(minus)):
		named, free_p, free_m = [], list(plus), list(minus)
	order = (lambda paths: sorted(paths, key=natural)) if mode == "name" else by_date
	rest, left_p, left_m = rank(order(free_p), order(free_m))
	rows = named + rest + [(p, None) for p in left_p] + [(None, m) for m in left_m]
	return rows, {"named": len(named), "ranked": len(rest), "order": "name" if mode == "name" else "date"}


def clean_rows(rows, plus, minus):
	known = {"plus": set(plus), "minus": set(minus)}
	seen = {"plus": set(), "minus": set()}
	out = []

	def take(side, value):
		if not isinstance(value, str) or value not in known[side] or value in seen[side]:
			return None
		seen[side].add(value)
		return value

	for row in rows if isinstance(rows, (list, tuple)) else []:
		if not isinstance(row, (list, tuple)) or len(row) != 2:
			continue
		pair = (take("plus", row[0]), take("minus", row[1]))
		if any(pair):
			out.append(pair)
	out += [(p, None) for p in plus if take("plus", p)]
	out += [(None, m) for m in minus if take("minus", m)]
	return out


def usable(rows):
	pairs, dropped = [], []
	for p, m in rows:
		sides = [(s, x) for s, x in (("plus", p), ("minus", m)) if x]
		if len(sides) < 2:
			dropped += [(s, x, "it has no pair") for s, x in sides]
			continue
		gone = [x for _s, x in sides if not os.path.isfile(x)]
		if gone:
			dropped += [(s, x, "the file is missing" if x in gone else f"its pair is missing: {os.path.basename(gone[0])}") for s, x in sides]
			continue
		if same_path(p) == same_path(m):
			dropped += [(s, x, "the same image is on both sides of the pair") for s, x in sides]
			continue
		pairs.append((p, m))
	return pairs, dropped


class Board:
	def __init__(self, plus=(), minus=(), rows=None):
		self.cols = {"plus": list(plus), "minus": list(minus)}
		self.on = False
		self.hand = False
		self.kept = None
		self.how = None
		self.past = []
		if rows is not None:
			self.kept, self.hand = list(rows), True
			self.set_on(True)

	def paths(self, side):
		return [p for p in self.cols[side] if p is not None]

	def rows(self):
		return list(zip(self.cols["plus"], self.cols["minus"])) if self.on else []

	def pairs(self):
		return [row for row in self.rows() if None not in row]

	def singles(self, side):
		return [p for p, q in zip(self.cols[side], self.cols[other(side)]) if p is not None and q is None] if self.on else []

	def mate(self, side, i):
		return self.on and 0 <= i < len(self.cols[side]) and None not in (self.cols["plus"][i], self.cols["minus"][i])

	def take(self, rows):
		rows = [row for row in rows if any(x is not None for x in row)]
		self.cols = {"plus": [p for p, _m in rows], "minus": [m for _p, m in rows]}

	def keep(self):
		self.past.append(({s: list(c) for s, c in self.cols.items()}, self.hand, self.how))
		del self.past[:-PAST]

	def undo(self):
		if not self.past:
			return False
		self.cols, self.hand, self.how = self.past.pop()
		return True

	def set_on(self, on):
		if bool(on) == self.on:
			return
		self.past = []
		if not on:
			self.kept = self.rows()
			self.cols = {s: self.paths(s) for s in SIDES}
			self.on = False
			return
		plus, minus = self.paths("plus"), self.paths("minus")
		self.on = True
		if self.kept is None:
			rows, self.how = arrange(plus, minus)
			self.take(rows)
			return
		before = {x for row in self.kept for x in row}
		self.take(clean_rows(self.kept, plus, minus))
		self.join({s: [p for p in self.paths(s) if p not in before] for s in SIDES})

	def join(self, fresh):
		for side in SIDES:
			new = [p for p in self.singles(side) if p in fresh.get(side, ())]
			waiting = self.singles(other(side))
			if not new or not waiting:
				continue
			rows, _how = arrange(*((new, waiting) if side == "plus" else (waiting, new)))
			mates = {row[SIDES.index(other(side))]: row[SIDES.index(side)] for row in rows if None not in row}
			moved = set(mates.values())
			mine, theirs = self.cols[side], self.cols[other(side)]
			self.cols[side] = [mates.get(q, p) if p is None else None if p in moved else p for p, q in zip(mine, theirs)]
			self.take(self.rows())

	def add(self, side, paths):
		have = {same_path(p) for p in self.paths(side)}
		new = []
		for p in paths:
			if same_path(p) not in have:
				have.add(same_path(p))
				new.append(p)
		if not new:
			return []
		self.keep()
		if not self.on:
			self.cols[side] += new
			return new
		if self.pairs() and not self.singles("plus") and not self.singles("minus"):
			self.hand = True
		self.cols[side] += new
		self.cols[other(side)] += [None] * len(new)
		if self.hand:
			self.join({side: new})
			return new
		rows, self.how = arrange(self.paths("plus"), self.paths("minus"))
		self.take(rows)
		return new

	def remove(self, side, paths):
		gone = set(paths) & set(self.paths(side))
		if not gone:
			return False
		self.keep()
		if self.on:
			self.hand = True
			self.cols[side] = [None if p in gone else p for p in self.cols[side]]
			self.take(self.rows())
		else:
			self.cols[side] = [p for p in self.cols[side] if p not in gone]
		return True

	def swap(self, side, i, j):
		col = self.cols[side]
		if i == j or not (0 <= i < len(col) and 0 <= j < len(col)) or col[i] is col[j] is None:
			return False
		self.keep()
		self.hand, self.how = True, None
		col[i], col[j] = col[j], col[i]
		if self.on:
			self.take(self.rows())
		return True

	def move(self, side, picked, to):
		col = self.cols[side]
		picked = sorted({i for i in picked if 0 <= i < len(col) and col[i] is not None})
		to = max(0, min(to, len(col)))
		block = [col[i] for i in picked]
		rest = [x for i, x in enumerate(col) if i not in set(picked)]
		at = to - sum(1 for i in picked if i < to)
		new = rest[:at] + block + rest[at:]
		if not block or new == col:
			return False
		self.keep()
		self.hand, self.how = True, None
		self.cols[side] = new
		if self.on:
			self.take(self.rows())
		return True

	def sort(self, mode):
		if not self.on:
			return False
		rows, how = arrange(self.paths("plus"), self.paths("minus"), mode)
		self.keep()
		self.hand = True
		self.how = how
		self.take(rows)
		return True
