"""Scripted demo (variant 22: 8 users, 4 objects, seed 17). Echoes inputs like a real terminal."""
import random, sys
from dac import *

SCRIPT = ["ghost", "Petrenko", "read", "1", "write", "2", "grant", "3", "read", "Ivanov",
          "grant", "3", "write", "Ivanov", "grant", "1", "read", "Ivanov", "read", "9", "quit",
          "Ivanov", "read", "3", "matrix", "quit"]

def run(seed=17, users=8, objects=4):
    us = make_users(users); m = make_matrix(us, objects, random.Random(seed))
    out = []
    it = iter(SCRIPT)
    def inp(prompt):
        try: v = next(it)
        except StopIteration: raise EOFError
        out.append(prompt + v); return v
    import builtins, io, contextlib
    buf = io.StringIO()
    # capture prints interleaved with echoed prompts
    real_print = builtins.print
    def p(*a, **k): out.append(" ".join(str(x) for x in a))
    builtins.print = p
    try:
        out.append("Access matrix (generated):"); out.append(format_matrix(us, m)); out.append("")
        session(us, m, inp)
    finally:
        builtins.print = real_print
    return "\n".join(out).split("\n"), us, m

if __name__ == "__main__":
    lines, us, m = run()
    print("\n".join(lines))
