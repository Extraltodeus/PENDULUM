import argparse
import shlex

CHAIN = "+"
SAMPLING = {"temperature": float, "top_p": float, "top_k": int, "repeat_penalty": float, "max_tokens": int}
CARRIERS = ("vector", "lora", "both")
LAYER_MODES = ("early", "band", "middle")
EXPORT_KINDS = ("cvec", "lora", "baked")
NEEDS_MODEL = {"profile": True, "generate": True, "export": True, ("lever", "build"): True, ("lever", "set"): True, ("lever", "clear"): True, ("goal", "train"): True, ("goal", "check"): True}


class UsageError(Exception):
	pass


class HelpShown(UsageError):
	pass


class Parser(argparse.ArgumentParser):
	def error(self, message):
		raise UsageError(f"{self.prog}: {message}")

	def exit(self, status=0, message=None):
		if status == 0:
			raise HelpShown("")
		raise UsageError((message or "").strip())


def pairs(text):
	if "=" not in text:
		raise argparse.ArgumentTypeError(f"'{text}' is not NAME=VALUE")
	k, v = text.split("=", 1)
	try:
		return k.strip(), float(v)
	except ValueError:
		raise argparse.ArgumentTypeError(f"'{v}' is not a number (in '{text}')")


def setting(text):
	if "=" not in text:
		raise argparse.ArgumentTypeError(f"'{text}' is not KEY=VALUE")
	k, v = text.split("=", 1)
	k = k.strip().replace("-", "_")
	if k not in SAMPLING:
		raise argparse.ArgumentTypeError(f"unknown sampling key '{k}' (known: {', '.join(SAMPLING)})")
	try:
		return k, SAMPLING[k](v)
	except ValueError:
		raise argparse.ArgumentTypeError(f"'{v}' is not a valid {k}")


def words(text):
	return [w.strip() for w in text.split(",") if w.strip()]


def sampling_options(p):
	p.add_argument("--temperature", type=float)
	p.add_argument("--top-p", type=float)
	p.add_argument("--top-k", type=int)
	p.add_argument("--repeat-penalty", type=float)
	p.add_argument("--max-tokens", type=int)


def commands():
	root = Parser(prog="pendulum", add_help=False)
	sub = root.add_subparsers(dest="cmd", metavar="COMMAND", parser_class=Parser)
	sub.add_parser("models", help="list the GGUF models found in the model folders")
	p = sub.add_parser("load", help="load a model (path, or part of a file name from `models`; none = the last one loaded)")
	p.add_argument("model", nargs="?", default="")
	p.add_argument("--ctx", type=int, default=0, help="context length (default: the settings)")
	p.add_argument("--no-lens", action="store_true", help="logit lens, no Jacobian lens")
	p.add_argument("--profile", action="store_true", help="also measure the baseline personality profile when none is saved")
	p.add_argument("--fresh", action="store_true", help="leave the saved lever values and system prompt of this model aside")
	sub.add_parser("unload", help="unload the model")
	sub.add_parser("status", help="model, levers, system prompt, sampling, coherence tests")
	p = sub.add_parser("profile", help="measure the personality profile (baseline without levers, current with them)")
	p.add_argument("--quick", action="store_true", help="quick profile of the steered model")
	lever = sub.add_parser("lever", help="list, create, build and set levers")
	ls = lever.add_subparsers(dest="sub", metavar="ACTION", parser_class=Parser)
	ls.required = True
	ls.add_parser("list", help="every lever with its value")
	p = ls.add_parser("create", help="define a new lever from words (built at its first use)")
	p.add_argument("name")
	p.add_argument("--plus", default="", help="the + pole in a few words")
	p.add_argument("--minus", default="", help="the - pole in a few words")
	p.add_argument("--seeds-plus", type=words, default=[], help="comma-separated words of the + pole")
	p.add_argument("--seeds-minus", type=words, default=[], help="comma-separated words of the - pole")
	p.add_argument("--desc-plus", default="", help="description of the + character (\"a warm, caring friend\")")
	p.add_argument("--desc-minus", default="", help="description of the - character")
	p = ls.add_parser("build", help="extract and calibrate levers now")
	p.add_argument("ids", nargs="+")
	p.add_argument("--again", action="store_true", help="extract them again from their definition (the old version comes back if it fails)")
	p = ls.add_parser("set", help="give levers a value (DOSE), e.g. warmth=-1 humor=0.8")
	p.add_argument("values", nargs="+", type=pairs)
	p.add_argument("--only", action="store_true", help="every other lever back to 0")
	ls.add_parser("clear", help="every lever back to 0")
	p = ls.add_parser("on", help="make levers active again")
	p.add_argument("ids", nargs="+")
	p = ls.add_parser("off", help="make levers inactive (kept at 0)")
	p.add_argument("ids", nargs="+")
	goal = sub.add_parser("goal", help="identity goals and their TRAIN")
	gs = goal.add_subparsers(dest="sub", metavar="ACTION", parser_class=Parser)
	gs.required = True
	gs.add_parser("list", help="every goal and its trained lever")
	p = gs.add_parser("create", help="define a goal (or change one with the same id)")
	p.add_argument("name")
	p.add_argument("--who", default="", help="who the model is")
	p.add_argument("--want", default="", help="what it wants")
	p.add_argument("--me", default="", help="who the user is to it")
	p.add_argument("--id", default="", help="goal id (default: from the name)")
	p = gs.add_parser("train", help="TRAIN: learn a lever that makes the model the goal's character")
	p.add_argument("id")
	p.add_argument("--carrier", choices=CARRIERS)
	p.add_argument("--steps", type=int)
	p.add_argument("--layers", choices=LAYER_MODES)
	p.add_argument("--width", type=int)
	p.add_argument("--rank", type=int)
	p.add_argument("--lam", type=float, help="preservation weight")
	p.add_argument("--source", default="", help="train on the weights of another model of the same family")
	p = gs.add_parser("check", help="ask the goal's questions (scored only with a judge)")
	p.add_argument("id")
	p = sub.add_parser("system", help="show or set the system prompt")
	p.add_argument("text", nargs="?")
	p.add_argument("--clear", action="store_true")
	p = sub.add_parser("sample", help="show or set the sampling for this process, e.g. temperature=0.8 max_tokens=200")
	p.add_argument("values", nargs="*", type=setting)
	p.add_argument("--reset", action="store_true", help="back to the settings")
	p = sub.add_parser("generate", help="send a message and stream the reply")
	p.add_argument("text")
	p.add_argument("--new", action="store_true", help="clear the dialogue first")
	p.add_argument("--seed", type=int)
	p.add_argument("--system", help="system prompt for this reply and the next ones")
	sampling_options(p)
	sub.add_parser("reset", help="clear the dialogue of this model")
	p = sub.add_parser("export", help="export the active levers (control vector, LoRA or baked GGUF)")
	p.add_argument("name")
	p.add_argument("--kind", choices=EXPORT_KINDS, default="cvec")
	p.add_argument("--dose", type=float, default=1.0)
	p.add_argument("--split", action="store_true", help="one file per lever")
	p = sub.add_parser("run", help="run the commands of a file, one per line")
	p.add_argument("file")
	p.add_argument("--keep-going", action="store_true", help="go on after a failed command")
	p = sub.add_parser("help", help="list the commands, or the options of one")
	p.add_argument("topic", nargs="*")
	return root, sub


ROOT, SUB = commands()


def parse(tokens):
	if not tokens:
		raise UsageError("empty command")
	return ROOT.parse_args(tokens)


def needs_model(ns):
	key = (ns.cmd, getattr(ns, "sub", None))
	return NEEDS_MODEL.get(key, NEEDS_MODEL.get(ns.cmd, False))


def split_line(line):
	lex = shlex.shlex(line, posix=True)
	lex.whitespace_split = True
	lex.escape = ""
	lex.commenters = ""
	try:
		return list(lex)
	except ValueError as exc:
		raise UsageError(f"cannot read the line: {exc}")


def chain(tokens):
	out, cur = [], []
	for t in tokens:
		if t == CHAIN:
			if cur:
				out.append(cur)
			cur = []
			continue
		cur.append(CHAIN if t == "\\" + CHAIN else t)
	if cur:
		out.append(cur)
	return out


def script_lines(text):
	for n, raw in enumerate(text.splitlines(), 1):
		line = raw.strip()
		if not line or line.startswith("#"):
			continue
		yield n, line


def help_text(topic=()):
	if not topic:
		return listing()
	p = SUB.choices.get(topic[0])
	if p is None:
		raise UsageError(f"unknown command '{topic[0]}'")
	if len(topic) > 1:
		act = next((a for a in p._actions if isinstance(a, argparse._SubParsersAction)), None)
		if act is None or topic[1] not in act.choices:
			raise UsageError(f"unknown action '{' '.join(topic)}'")
		p = act.choices[topic[1]]
	return p.format_help()


def listing():
	rows = []
	for act in SUB._choices_actions:
		rows.append((act.dest, act.help or ""))
		p = SUB.choices[act.dest]
		inner = next((a for a in p._actions if isinstance(a, argparse._SubParsersAction)), None)
		for a in inner._choices_actions if inner else ():
			rows.append((f"{act.dest} {a.dest}", a.help or ""))
	w = max(len(r[0]) for r in rows)
	return "\n".join(f"  {a.ljust(w)}  {b}" for a, b in rows) + "\n\n`help COMMAND [ACTION]` shows the options of one command."
