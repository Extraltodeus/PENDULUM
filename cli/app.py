import argparse
import os
import sys

from cli.grammar import HelpShown, Parser, UsageError, chain, help_text, listing, parse, script_lines, split_line

USAGE = 2
FAILED = 1
SETUP = 3
STOPPED = 130
DEPTH = 8


def global_parser():
	p = Parser(prog="pendulum_cli.py", add_help=False, formatter_class=argparse.RawDescriptionHelpFormatter, description="Pendulum without the window: load a model, create and set levers (DOSE), TRAIN goals, generate.\nSeveral commands in one call are separated by a lone +, e.g.\n  pendulum_cli.py load qwen + lever set warmth=-1 + generate \"Hello\"\nNo command opens the shell (the model stays loaded between commands).", epilog="commands:\n" + listing())
	p.add_argument("-h", "--help", action="store_true", help="show this help")
	p.add_argument("--data-dir", default="", help="working folder for this run (settings, levers, profiles, exports)")
	p.add_argument("--model", default="", help="load this model before the commands")
	p.add_argument("--no-lens", action="store_true", help="every load uses the logit lens (no Jacobian lens, never a lens download)")
	p.add_argument("--json", action="store_true", help="one JSON object per command on stdout")
	p.add_argument("-q", "--quiet", action="store_true", help="only warnings and errors on stderr")
	p.add_argument("--calibrate", action="store_true", help="coherence test: calibrate new levers on real generations")
	p.add_argument("--guard", action="store_true", help="coherence test: guard every change of the levers")
	p.add_argument("--judge", action="store_true", help="coherence test: use the judge model of the settings")
	p.add_argument("--judge-model", default="", help="coherence test: use this judge model")
	p.add_argument("--coherence", action="store_true", help="all three coherence tests (judge from the settings)")
	p.add_argument("--keep-going", action="store_true", help="go on after a failed command")
	p.add_argument("rest", nargs=argparse.REMAINDER, metavar="COMMAND", help="a command and its arguments (list below); several joined by a lone +")
	return p


def utf8():
	for f in (sys.stdin, sys.stdout, sys.stderr):
		try:
			f.reconfigure(encoding="utf-8", errors="replace")
		except (AttributeError, ValueError):
			pass


class App:
	def __init__(self, opts, out):
		self.opts = opts
		self.out = out
		self.session = None
		self.cmds = None
		self.runner = None
		self.depth = 0

	def start(self):
		if self.cmds is not None:
			return self.cmds
		from cli.commands import Commands
		from cli.headless import Headless, Runner, coherence_force

		o = self.opts
		force = coherence_force(o.calibrate or o.coherence, o.guard or o.coherence, o.judge or o.coherence, o.judge_model)
		self.runner = Runner(on_stop=lambda: self.out.note("stopping at the next safe point (Ctrl+C again quits at once)", "warn"))
		self.session = self.runner.call(lambda: Headless(self.out.event, force))
		self.session.stop_event = self.runner.stop
		self.cmds = Commands(self.session, self.runner, self.out, force, o.no_lens)
		return self.cmds

	def name(self, ns):
		return " ".join(x for x in (ns.cmd, getattr(ns, "sub", None)) if x)

	def execute(self, ns, keep_going=False):
		from cli.commands import Failed, Result, StoppedByUser

		if ns.cmd == "help":
			self.out.result("help", Result({"help": help_text(ns.topic)}, help_text(ns.topic)))
			return 0
		if ns.cmd == "run":
			return self.run_file(ns.file, keep_going or ns.keep_going)
		try:
			res = self.start().run(ns)
		except StoppedByUser as exc:
			self.out.failure(self.name(ns), str(exc), STOPPED)
			return STOPPED
		except (Failed, UsageError) as exc:
			self.out.failure(self.name(ns), str(exc), FAILED)
			return FAILED
		except Exception as exc:
			self.out.failure(self.name(ns), str(exc) if type(exc) is RuntimeError else f"{type(exc).__name__}: {exc}", FAILED)
			return FAILED
		self.out.result(self.name(ns), res)
		return 0

	def run_all(self, items, keep_going=False):
		code = 0
		for ns in items:
			got = self.execute(ns, keep_going)
			if got == STOPPED:
				return got
			if got:
				code = got
				if not keep_going:
					return code
		return code

	def line(self, text, keep_going=False):
		try:
			items = [parse(t) for t in chain(split_line(text))]
		except HelpShown:
			return 0
		except UsageError as exc:
			self.out.failure(text.split(" ", 1)[0], str(exc) or "bad command", USAGE)
			return USAGE
		return self.run_all(items, keep_going)

	def run_file(self, path, keep_going=False):
		if self.depth >= DEPTH:
			self.out.failure("run", f"{path}: `run` nested more than {DEPTH} times", FAILED)
			return FAILED
		try:
			with open(path, encoding="utf-8-sig") as f:
				text = f.read()
		except OSError as exc:
			self.out.failure("run", f"cannot read {path}: {exc}", FAILED)
			return FAILED
		items = []
		for n, line in script_lines(text):
			try:
				items += [parse(t) for t in chain(split_line(line))]
			except UsageError as exc:
				self.out.failure("run", f"{path}:{n}: {exc}", USAGE)
				return USAGE
		self.depth += 1
		try:
			return self.run_all(items, keep_going)
		finally:
			self.depth -= 1

	def leave(self, code):
		sys.stdout.flush()
		sys.stderr.flush()
		s = self.session
		if s is not None and s.engine is not None and s.engine.loaded:
			os._exit(code)
		sys.exit(code)


def data_dir(path):
	path = os.path.abspath(os.path.expanduser(path))
	try:
		os.makedirs(path, exist_ok=True)
	except OSError as exc:
		return "", f"working folder {path} cannot be created: {exc}"
	if not os.access(path, os.W_OK):
		return "", f"working folder {path} cannot be written"
	return path, ""


def main(argv=None):
	utf8()
	argv = sys.argv[1:] if argv is None else list(argv)
	gp = global_parser()
	try:
		opts = gp.parse_args(argv)
	except UsageError as exc:
		sys.stderr.write(f"error: {exc}\n")
		return USAGE
	if opts.help:
		sys.stdout.write(gp.format_help())
		return 0
	if opts.data_dir:
		path, why = data_dir(opts.data_dir)
		if why:
			sys.stderr.write(f"error: {why}\n")
			return SETUP
		os.environ["PENDULUM_DATA_DIR"] = path
	import config

	if config.DATA_DIR_ERROR:
		sys.stderr.write(f"error: {config.DATA_DIR_ERROR}\nThe CLI does not fall back to another folder: fix workdir.json or pass --data-dir.\n")
		return SETUP
	from cli.output import Output

	out = Output(opts.json, opts.quiet)
	try:
		items = [parse(t) for t in chain(opts.rest)]
	except HelpShown:
		return 0
	except UsageError as exc:
		sys.stderr.write(f"error: {exc}\n")
		return USAGE
	if opts.model:
		items.insert(0, parse(["load", opts.model]))
	from engine import crashlog

	crashlog.install(config.DATA_DIR)
	app = App(opts, out)
	if not items:
		from cli.shell import Shell

		app.leave(Shell(app).loop())
	if all(ns.cmd == "help" for ns in items):
		return app.run_all(items)
	app.leave(app.run_all(items, opts.keep_going))
