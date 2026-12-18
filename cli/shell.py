import cmd
import sys

from cli.grammar import SUB

QUIT = ("quit", "exit", "EOF")


class Shell(cmd.Cmd):
	intro = "Pendulum shell: `help` lists the commands, `quit` leaves. The model stays loaded between commands."

	def __init__(self, app):
		super().__init__()
		self.app = app
		self.code = 0
		self.piped = not sys.stdin.isatty() or app.opts.json

	@property
	def prompt(self):
		if self.piped:
			return ""
		s = self.app.session
		info = (s.info or {}) if s is not None and s.engine is not None and s.engine.loaded else {}
		return f"pendulum[{info['name']}]> " if info.get("name") else "pendulum> "

	def onecmd(self, line):
		line = line.strip()
		if line in QUIT:
			return True
		if not line:
			return False
		got = self.app.line(line, keep_going=True)
		self.code = max(self.code, got) if self.piped else got
		return False

	def completenames(self, text, *ignored):
		return [n for n in list(SUB.choices) + ["quit"] if n.startswith(text)]

	def completedefault(self, text, line, begidx, endidx):
		words = line.split()
		p = SUB.choices.get(words[0]) if words else None
		if p is None:
			return []
		names = [o for a in p._actions for o in a.option_strings if o.startswith("--")]
		for a in p._actions:
			if getattr(a, "choices", None) and isinstance(a.choices, dict):
				names += list(a.choices)
		return [n for n in names if n.startswith(text)]

	def loop(self):
		if not self.piped:
			print(self.intro, flush=True)
		while True:
			try:
				self.cmdloop("")
				return self.code
			except KeyboardInterrupt:
				print("\n(`quit` leaves the shell)", flush=True)
