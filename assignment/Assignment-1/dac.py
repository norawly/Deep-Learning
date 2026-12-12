#!/usr/bin/env python3
"""Discretionary access control (DAC) model: access matrix + interactive session.

Cell encoding (3 bits): bit0 (1) = Delegate Rights, bit1 (2) = Write, bit2 (4) = Read.
0 = Full Denial, 7 = Full Access.
"""
import argparse
import random

DELEGATE, WRITE, READ = 1, 2, 4
FULL = READ | WRITE | DELEGATE
RIGHTS = {"read": READ, "write": WRITE, "delegate": DELEGATE}
PROMPT = "Awaiting your commands> "


def has_bit(cell, n):
    """Bit n (1..3) is set if floor(cell / 2^(n-1)) is odd."""
    return (cell // 2 ** (n - 1)) % 2 == 1


def can(cell, right):
    return has_bit(cell, {DELEGATE: 1, WRITE: 2, READ: 3}[right])


def describe(cell):
    if cell == 0:
        return "Deny"
    if cell == FULL:
        return "Full Access"
    names = []
    if can(cell, READ):
        names.append("Read")
    if can(cell, WRITE):
        names.append("Write")
    if can(cell, DELEGATE):
        names.append("Delegate Rights")
    return ", ".join(names)


def make_users(m):
    pool = ["Petrenko", "Ivanov", "Cybulenko", "Kovalenko", "Shevchenko", "Bondarenko",
            "Melnyk", "Tkachenko", "Kravchenko", "Oliynyk", "Savchenko", "Marchenko"]
    if m - 1 > len(pool):
        raise ValueError("too many users requested")
    return ["admin"] + pool[: m - 1]


def make_matrix(users, n_objects, rng):
    """Row per user, column per object. admin row = 7, others random 0..7."""
    return [[FULL if u == "admin" else rng.randint(0, FULL) for _ in range(n_objects)]
            for u in users]


def format_matrix(users, matrix):
    n = len(matrix[0])
    heads = ["Subject / Object"] + [f"Object{j + 1}" for j in range(n)]
    rows = [[u] + [describe(c) for c in row] for u, row in zip(users, matrix)]
    widths = [max(len(r[i]) for r in [heads] + rows) for i in range(len(heads))]
    line = lambda r: "| " + " | ".join(x.ljust(w) for x, w in zip(r, widths)) + " |"
    sep = "|-" + "-|-".join("-" * w for w in widths) + "-|"
    return "\n".join([line(heads), sep] + [line(r) for r in rows])


def format_numeric(users, matrix):
    return "\n".join(f"{u:<12}" + " ".join(str(c) for c in row) for u, row in zip(users, matrix))


def grant(users, matrix, grantor, obj, right, target):
    """Return (ok, message). Grantor needs Delegate on obj and must hold the right."""
    if target not in users:
        return False, "Operation denied. Unknown user."
    if target == "admin":
        return False, "Operation denied. The administrator's rights cannot be changed."
    gi, ti = users.index(grantor), users.index(target)
    if not can(matrix[gi][obj], DELEGATE):
        return False, "Operation denied. You do not have the right to delegate on this object."
    if not can(matrix[gi][obj], right):
        return False, "Operation denied. You cannot grant a right you do not hold."
    matrix[ti][obj] |= right
    return True, "Operation succeeded."


def ask_object(n, inp):
    raw = inp("Which object is the operation performed on? ").strip()
    if not raw.isdigit() or not 1 <= int(raw) <= n:
        print(f"Invalid object. Choose a number from 1 to {n}.")
        return None
    return int(raw) - 1


def session(users, matrix, inp=input):
    n = len(matrix[0])
    while True:
        try:
            name = inp("User: ").strip()
        except EOFError:
            return
        if name not in users:
            print("Identification failed. Unknown user.")
            continue
        i = users.index(name)
        print("Identification succeeded. Welcome to the system.")
        print("Your permissions:")
        for j in range(n):
            print(f"Object{j + 1}: {describe(matrix[i][j])}")
        while True:
            try:
                cmd = inp(PROMPT).strip().lower()
            except EOFError:
                return
            if cmd in ("read", "write"):
                j = ask_object(n, inp)
                if j is None:
                    continue
                if can(matrix[i][j], RIGHTS[cmd]):
                    print("Operation succeeded.")
                else:
                    print("Operation denied. You do not have permission to perform this action.")
            elif cmd == "grant":
                j = ask_object(n, inp)
                if j is None:
                    continue
                r = inp("Which right is being granted? ").strip().lower()
                if r not in RIGHTS:
                    print("Invalid right. Use: read, write, delegate.")
                    continue
                t = inp("To which user is the right being granted? ").strip()
                print(grant(users, matrix, name, j, RIGHTS[r], t)[1])
            elif cmd == "matrix":
                print(format_matrix(users, matrix))
            elif cmd == "help":
                print("Commands: read, write, grant, matrix, help, quit")
            elif cmd == "quit":
                print(f"Session for user {name} ended. Goodbye!")
                break
            elif cmd:
                print("Unknown command. Type 'help'.")


def main():
    p = argparse.ArgumentParser(description="DAC access matrix demo")
    p.add_argument("-u", "--users", type=int, required=True, help="number of subjects (incl. admin)")
    p.add_argument("-o", "--objects", type=int, required=True, help="number of objects")
    p.add_argument("--seed", type=int, default=None, help="RNG seed for reproducible matrix")
    a = p.parse_args()
    users = make_users(a.users)
    matrix = make_matrix(users, a.objects, random.Random(a.seed))
    print("Access matrix (generated):")
    print(format_matrix(users, matrix))
    print()
    session(users, matrix)


if __name__ == "__main__":
    main()
