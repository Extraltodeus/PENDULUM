LINES = 8


def words(shown, raw):
	if shown:
		return [tuple(w) for w in shown]
	out, seen = [], set()
	for s in raw or []:
		w = s.strip()
		if w and w.lower() not in seen:
			seen.add(w.lower())
			out.append((w, w))
	return out


def sides(info):
	return words(info.get("words_minus"), info.get("reads_as_minus")), words(info.get("words_plus"), info.get("reads_as"))


def joined(items):
	return " · ".join(w for w, _raw in items)


def poles(info, typed):
	return tuple(", ".join(w for w, _raw in items[:2]) or name for items, name in zip(sides(info), typed))


def pole_row(pair):
	return f"− {pair[0]}   ↔   + {pair[1]}"


def missing(trait):
	if trait.get("no_lexicon"):
		return "its words are not single tokens here"
	if trait.get("from_goal"):
		return "made from a goal's character"
	gone = [name for key, name in (("seeds_plus", "PLUS WORDS"), ("seeds_minus", "MINUS WORDS")) if not trait.get(key)]
	return "needs " + " and ".join(gone) if gone else "not profiled yet"
