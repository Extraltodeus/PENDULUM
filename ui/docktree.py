V, H = 0, 1
GAP = 6


def leaves(node):
	if isinstance(node, str):
		return [node]
	return [k for child in node for k in leaves(child)]


def copy(node):
	return node if isinstance(node, str) else [copy(child) for child in node]


def name(node, axis=V, root=True):
	if isinstance(node, str):
		return node
	text = ("+" if axis == V else "|").join(name(child, 1 - axis, False) for child in node)
	return text if root else f"({text})"


def spot(node, key, axis=V):
	for i, child in enumerate(node):
		if child == key:
			return node, i, axis
		if isinstance(child, list):
			found = spot(child, key, 1 - axis)
			if found is not None:
				return found
	return None


def stacks(node, axis=V, root=True):
	if isinstance(node, str):
		return []
	own = [(name(node, axis, root), node, axis)] if len(node) > 1 else []
	return own + [s for child in node for s in stacks(child, 1 - axis, False)]


def chain(node, key, axis=V, root=True):
	for child in node:
		if child == key:
			return [(name(node, axis, root), key)]
		if isinstance(child, list) and key in leaves(child):
			return [(name(node, axis, root), name(child, 1 - axis, False))] + chain(child, key, 1 - axis, False)
	return []


def extent(node, along, size, axis=V):
	if isinstance(node, str):
		return size(node)
	parts = [extent(child, along, size, 1 - axis) for child in node]
	if not parts:
		return 0
	return sum(parts) + GAP * (len(parts) - 1) if axis == along else max(parts)


def tidy(node, axis=V):
	if isinstance(node, str):
		return None, [node]
	items = []
	for child in node:
		side, got = tidy(child, 1 - axis)
		if side is None or side == axis:
			items += got
		elif got:
			items.append(got)
	if len(items) != 1:
		return axis, items
	return (None, items) if isinstance(items[0], str) else (1 - axis, items[0])


def settle(slots):
	out = []
	for slot in slots:
		side, items = tidy(slot)
		if side == H:
			out += [[item] if isinstance(item, str) else item for item in items]
		elif items:
			out.append(items)
	return out


def settle_col(slots):
	out = []
	for slot in slots:
		side, items = tidy(slot)
		if side == V:
			out += [[item] for item in items]
		elif side == H:
			out.append([items])
		elif items:
			out.append(items)
	return out


def pluck(node, key):
	found = spot(node, key)
	if found is not None:
		found[0].pop(found[1])


def place(root, a, b, zone):
	if zone == "out-top":
		root.insert(0, a)
		return
	if zone == "out-bottom":
		root.append(a)
		return
	want = V if zone in ("top", "bottom") else H
	after = zone in ("bottom", "right")
	node, i, axis = spot(root, b)
	if axis == want:
		node.insert(i + after, a)
	else:
		node[i] = [b, a] if after else [a, b]


def clean(node, known, seen):
	if isinstance(node, str):
		if node not in known or node in seen:
			return None
		seen.add(node)
		return node
	if not isinstance(node, list):
		return None
	out = [clean(child, known, seen) for child in node]
	return [child for child in out if child]
