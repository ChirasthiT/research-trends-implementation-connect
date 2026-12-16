"""The five Tcl commands present in the uploaded DB4HLS export."""

from __future__ import annotations

from functools import lru_cache


# (kind, named function, target array/loop, dimension), category, numeric.
# A missing inline command and an explicit "-off" remain distinguishable.
@lru_cache(maxsize=8192)
def parse_line(line: str):
    words = line.replace('"', "").split()
    cmd, *args = words
    opts = {}
    locations = []
    i = 0
    while i < len(args):
        key = args[i]
        if key in {"-factor", "-type", "-dim", "-core", "-period"}:
            opts[key] = args[i + 1]
            i += 2
        elif key == "-off":
            opts[key] = True
            i += 1
        elif key.startswith("-"):
            raise ValueError(f"Unexpected Tcl option in {line!r}")
        else:
            locations.append(key)
            i += 1
    if cmd == "create_clock" and not locations:
        return ("clock", "", "", ""), "clock", float(opts["-period"])
    if cmd == "set_directive_unroll" and len(locations) == 1:
        fun, loop = locations[0].split("/")
        return ("unroll", fun, loop, ""), "unroll", float(opts["-factor"])
    if cmd == "set_directive_resource" and len(locations) == 2:
        return ("resource", *locations, ""), "resource:" + opts["-core"], 0.0
    if cmd == "set_directive_array_partition" and len(locations) == 2:
        return (
            ("partition", *locations, opts["-dim"]),
            "partition:" + opts["-type"],
            float(opts.get("-factor", 0)),
        )
    if cmd == "set_directive_inline" and len(locations) == 1:
        return ("inline", locations[0], "", ""), "inline:off" if opts.get("-off") else "inline:on", 0.0
    raise ValueError(f"Unexpected DB4HLS directive {line!r}")


def parse_script(script: str):
    result = {}
    for line in script.splitlines():
        if line.strip():
            key, category, number = parse_line(line.strip())
            if key in result:
                raise ValueError(f"Duplicate directive site {key} in one configuration.")
            result[key] = (category, number)
    return result
