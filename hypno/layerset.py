def layer_ranges(layers):
	out = []
	for l in sorted({int(x) for x in layers or ()}):
		if out and l == out[-1][1] + 1:
			out[-1][1] = l
		else:
			out.append([l, l])
	return out


def layer_text(layers):
	return ", ".join(f"L{a}" if a == b else f"L{a}–L{b}" for a, b in layer_ranges(layers))


def layer_suffix(layers):
	parts = [f"{a}" if a == b else f"{a}-{b}" for a, b in layer_ranges(layers)]
	return f"L{'_'.join(parts)}off" if parts else ""


def with_layers(name, layers):
	suf = layer_suffix(layers)
	name = (name or "").strip()
	if not suf or name.lower().endswith("_" + suf.lower()) or name.lower() == suf.lower():
		return name
	return f"{name}_{suf}" if name else suf
