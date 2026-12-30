"""Lines of the live relays against this morning's logs of the same stretch and against the bag written as a log, stamps left out.
The scans count as one kind here: which of them is the LiDAR line depends on the first scan that arrives."""
import os, re, difflib
B = os.path.expanduser("~/bag_check/"); C = B + "config_check/"
def read(path):
    K = {"pose": [], "second pose": [], "scan": [], "IMU": []}; marks = 0
    for l in open(path):
        if l[0] != "[": continue
        t = l[l.index("]") + 1:].rstrip("\n")
        if t.startswith("SCAN"): K["scan"].append(t[4:]); marks += 1
        elif t[0] == "[": K["scan"].append(t)
        elif t[0] in "+-": K["pose"].append(t)
        elif t[:4] in ("MAP,", "ODOM"): K["second pose"].append(t)
        else: K["IMU"].append(t)
    return K, marks
def compare(name, a, b, kinds):
    A, B_ = read(a)[0], read(b)[0]
    for k in kinds:
        m = difflib.SequenceMatcher(None, A[k], B_[k], autojunk=False) if len(A[k]) < 3000 else None
        x, y = A[k], B_[k]
        # overlap: from the first line of the later start to the end of the shorter one, matched as a sequence
        def at(p, q):
            for n in range(0, 400):
                key = p[n:n + 40]
                for i in range(len(q) - 39):
                    if q[i] == key[0] and q[i:i + 40] == key: return n, i
        found = at(x, y); found = found or (lambda r: r and r[::-1])(at(y, x))
        if not found: print(f"{name} {k}: no common stretch found"); continue
        i, j = found; same = 0; miss_a = miss_b = other = 0
        while i < len(x) and j < len(y):
            if x[i] == y[j]: same += 1; i += 1; j += 1; continue
            for s in range(1, 60):          # a message missing in one of them
                if x[i:i + 3] == y[j + s:j + s + 3]: miss_a += s; j += s; break
                if x[i + s:i + s + 3] == y[j:j + 3]: miss_b += s; i += s; break
            else: other += 1; i += 1; j += 1
        print(f"{name:34s} {k:12s} same {same}, only in the first {miss_b}, only in the second {miss_a}, different {other}")
if __name__ == "__main__":
    P = ("pose", "second pose", "scan")
    compare("odom: now / earlier", C + "A_hard_3_relay_lines.log", B + "live_corr/odom_off_relay_lines.log", P)
    compare("map: now / earlier", C + "D_map_full_relay_lines.log", B + "live_corr/map_off_relay_lines.log", P)
    compare("odom: now / bag as a log", C + "A_hard_3_relay_lines.log", B + "scans/odom_all.log", P)
    compare("map: now / bag as a log", C + "D_map_full_relay_lines.log", B + "scans/map_all.log", P)
    compare("odom, 1 decimal: now / bag", C + "C_odom_plain_relay_lines.log", C + "bag/odom_default.log", P[:2])
    compare("map, 1 decimal: now / bag", C + "C_map_plain_relay_lines.log", C + "bag/map_default.log", P[:2])
    for c in ("A_hard_3", "D_map_full", "C_odom_plain", "C_map_plain"):
        k, marks = read(C + c + "_relay_lines.log"); print(c, {a: len(b) for a, b in k.items()}, "of them SCAN lines", marks, "| values per scan", {len(s.split(",")) for s in k["scan"]})
