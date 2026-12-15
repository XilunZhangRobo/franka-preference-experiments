"""Evaluate a small bounded Python syntax subset using only supplied simulation callbacks."""

import ast
import math
import operator

PROGRAM_GUIDE = """Write plain Python statements. move(x,y,z,roll,pitch,yaw,gap) takes seven finite numbers and returns the seven measured values. state() reads those values. surface("metric" or "agent", u, v) takes integer pixel coordinates and returns XYZ or None. print(...) records values. Use ordinary assignments and unpacking, numbers, short strings, True/False/None, lists, tuples, indexing/slicing, if/else, and for over range(...) or a list/tuple. Local def helpers support positional parameters, defaults, and return. Calls accept positional arguments and *sequence. Available builtins: range, min, max, abs, round, len, int, float. Operators: + - * / // %, numeric comparisons, equality, is/is not None, and/or/not. No imports, attributes, comprehensions, recursion, keyword arguments or while loops. Each range or sequence has at most 128 elements. At most 128 sensor calls and 40 print calls. At most 12 move calls per program (or the smaller remaining budget)."""

_ARITH = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}
_BUILTINS = {
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "len": len,
    "int": int,
    "float": float,
    "range": range,
}
_ALLOWED = {
    ast.Module,
    ast.Assign,
    ast.Expr,
    ast.If,
    ast.For,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Pass,
    ast.Name,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Subscript,
    ast.Slice,
    ast.Load,
    ast.Store,
    ast.Call,
    ast.Starred,
    ast.UnaryOp,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.BinOp,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.Compare,
    *_ARITH,
    *_COMPARE,
}
_RESERVED = {*_BUILTINS, "move", "state", "surface", "print"}


def _number(value):
    return type(value) in (int, float)


def _size(value, depth=0):
    """Limit expanded size too: nested repeated references can grow exponentially."""
    if depth > 12:
        raise ValueError("Value nested too deeply")
    if value is None or type(value) is bool:
        return 1
    if _number(value):
        if not math.isfinite(value) or abs(value) > 1e12:
            raise ValueError("Number outside supported magnitude")
        return 1
    if type(value) is str and len(value) <= 256:
        return 1 + len(value)
    if type(value) in (list, tuple, range) and len(value) <= 128:
        n = 1
        for item in value:
            n += _size(item, depth + 1)
            if n > 512:
                raise ValueError("Expanded value too large")
        return n
    raise ValueError("Unsupported or oversized value")


def _checked(value):
    _size(value)
    return value


class _Return(Exception):
    pass


class _Interpreter:
    def __init__(self, move, surface, state, max_moves):
        self.callbacks = {"move": move, "surface": surface, "state": state}
        self.limit = max_moves
        self.moves = 0
        self.sensor_reads = 0
        self.log = []
        self.steps = 6000
        self.globals = {}
        self.functions = {}
        self.stack = []

    def tick(self):
        self.steps -= 1
        if self.steps < 0:
            raise ValueError("Program execution budget exceeded")

    def bind(self, target, value, env):
        if isinstance(target, ast.Name):
            if target.id in _RESERVED or target.id in self.functions:
                raise ValueError("Reserved name in assignment")
            env[target.id] = value
        elif isinstance(target, (ast.List, ast.Tuple)):
            if type(value) not in (list, tuple, range) or len(target.elts) != len(value):
                raise ValueError("Unpacking requires matching lengths")
            for node, item in zip(target.elts, value):
                self.bind(node, item, env)
        else:
            raise ValueError("Assign to names or unpacking patterns only")

    def block(self, body, env):
        for n in body:
            self.tick()
            if isinstance(n, ast.Assign):
                value = self.expr(n.value, env)
                for t in n.targets:
                    self.bind(t, value, env)
            elif isinstance(n, ast.Expr):
                self.expr(n.value, env)
            elif isinstance(n, ast.If):
                self.block(n.body if self.expr(n.test, env) else n.orelse, env)
            elif isinstance(n, ast.For):
                seq = self.expr(n.iter, env)
                if type(seq) not in (tuple, list, range):
                    raise ValueError("for requires a list, tuple or range")
                for item in seq:
                    self.tick()
                    self.bind(n.target, item, env)
                    self.block(n.body, env)
                self.block(n.orelse, env)
            elif isinstance(n, ast.FunctionDef):
                if self.stack or n.name in _RESERVED or n.name in env or n.name in self.functions:
                    raise ValueError("Invalid helper definition")
                defaults = [self.expr(d, env) for d in n.args.defaults]
                self.functions[n.name] = (n, defaults)
            elif isinstance(n, ast.Return):
                if not self.stack:
                    raise ValueError("return outside helper")
                raise _Return(self.expr(n.value, env) if n.value else None)
            elif not isinstance(n, ast.Pass):
                raise ValueError("Unsupported statement")

    def expr(self, n, env):
        self.tick()
        if isinstance(n, ast.Constant):
            return _checked(n.value)
        if isinstance(n, ast.Name):
            return env[n.id] if n.id in env else self.globals[n.id]
        if isinstance(n, (ast.List, ast.Tuple)):
            values = [self.expr(x, env) for x in n.elts]
            return _checked(values if isinstance(n, ast.List) else tuple(values))
        if isinstance(n, ast.Subscript):
            value = self.expr(n.value, env)
            if isinstance(n.slice, ast.Slice):
                key = slice(
                    *(
                        self.expr(v, env) if v else None
                        for v in (n.slice.lower, n.slice.upper, n.slice.step)
                    )
                )
            else:
                key = self.expr(n.slice, env)
            return _checked(value[key])
        if isinstance(n, ast.UnaryOp):
            value = self.expr(n.operand, env)
            if isinstance(n.op, ast.Not):
                return not value
            return _checked(-value if isinstance(n.op, ast.USub) else +value)
        if isinstance(n, ast.BinOp):
            a, b = self.expr(n.left, env), self.expr(n.right, env)
            if not (_number(a) and _number(b)):
                if not (
                    isinstance(n.op, ast.Add)
                    and type(a) is type(b)
                    and type(a) in (str, list, tuple)
                ):
                    raise ValueError("Non-numeric operator")
            return _checked(_ARITH[type(n.op)](a, b))
        if isinstance(n, ast.BoolOp):
            for child in n.values:
                value = self.expr(child, env)
                if (not value and isinstance(n.op, ast.And)) or (
                    value and isinstance(n.op, ast.Or)
                ):
                    break
            return value
        if isinstance(n, ast.Compare):
            a = self.expr(n.left, env)
            for op, child in zip(n.ops, n.comparators):
                b = self.expr(child, env)
                if not _COMPARE[type(op)](a, b):
                    return False
                a = b
            return True
        if isinstance(n, ast.Call):
            args = []
            for arg in n.args:
                if isinstance(arg, ast.Starred):
                    seq = self.expr(arg.value, env)
                    if type(seq) not in (list, tuple, range):
                        raise ValueError("Expected sequence after *")
                    args.extend(seq)
                else:
                    args.append(self.expr(arg, env))
                if len(args) > 128:
                    raise ValueError("Too many arguments")
            return _checked(self.call(n.func.id, args))
        raise ValueError("Unsupported expression")

    def call(self, name, args):
        if name in self.functions:
            fn, defaults = self.functions[name]
            names = [a.arg for a in fn.args.args]
            if not len(names) - len(defaults) <= len(args) <= len(names):
                raise ValueError("Wrong helper argument count")
            if name in self.stack or len(self.stack) >= 8:
                raise ValueError("Recursive or excessive helper nesting")
            values = args + defaults[len(args) - (len(names) - len(defaults)) :]
            self.stack.append(name)
            try:
                self.block(fn.body, dict(zip(names, values)))
            except _Return as ret:
                return ret.args[0]
            finally:
                self.stack.pop()
            return None
        if name == "round" and len(args) == 2:
            if type(args[1]) is not int or not -15 <= args[1] <= 15:
                raise ValueError("round precision must be an integer between -15 and 15")
        if name in _BUILTINS:
            return _BUILTINS[name](*args)
        if name == "print":
            if len(self.log) >= 40 or sum(_size(v) for v in args) > 512:
                raise ValueError("Print budget exceeded")
            msg = " ".join(str(v) for v in args)
            if len(msg) > 2048:
                raise ValueError("Printed message too long")
            self.log.append(msg)
            return None
        if name == "move":
            if len(args) != 7 or not all(_number(a) for a in args):
                raise ValueError("move requires seven numbers")
            if self.moves >= self.limit:
                raise ValueError("Move budget exceeded")
            self.moves += 1
        elif name == "surface":
            if (
                len(args) != 3
                or args[0] not in ("metric", "agent")
                or not all(type(v) is int for v in args[1:])
            ):
                raise ValueError("surface requires a camera and integer u,v")
        elif name == "state":
            if args:
                raise ValueError("state takes no arguments")
        else:
            raise ValueError(f"Unknown function {name}")
        if name in ("surface", "state"):
            self.sensor_reads += 1
            if self.sensor_reads > 128:
                raise ValueError("Sensor-read budget exceeded")
        return self.callbacks[name](*args)


def execute(source, *, move, surface, state, max_moves=12):
    """Run the subset, raising ValueError on invalid input. Completed moves are real."""
    if (
        type(source) is not str
        or len(source) > 8192
        or type(max_moves) is not int
        or not 0 <= max_moves <= 12
    ):
        raise ValueError("Invalid source size or move budget")
    try:
        tree = ast.parse(source)
        nodes = list(ast.walk(tree))
        if len(nodes) > 1200:
            raise ValueError("Program too large")
        for n in nodes:
            if type(n) not in _ALLOWED:
                raise ValueError(f"Unsupported syntax {type(n).__name__}")
            if isinstance(n, ast.Name) and n.id.startswith("_"):
                raise ValueError("Private names are unavailable")
            if isinstance(n, ast.Call) and (not isinstance(n.func, ast.Name) or n.keywords):
                raise ValueError("Only direct positional calls are supported")
            if isinstance(n, ast.FunctionDef):
                a = n.args
                names = [v.arg for v in a.args]
                if (
                    a.vararg
                    or a.kwarg
                    or a.kwonlyargs
                    or a.posonlyargs
                    or n.decorator_list
                    or n.returns
                    or getattr(n, "type_params", ())
                    or n.name.startswith("_")
                    or any(
                        v.annotation or v.arg.startswith("_") or v.arg in _RESERVED for v in a.args
                    )
                    or len(set(names)) != len(names)
                ):
                    raise ValueError("Invalid positional helper definition")
        vm = _Interpreter(move, surface, state, max_moves)
        vm.block(tree.body, vm.globals)
        return {"moves": vm.moves, "log": vm.log}
    except (SyntaxError, ArithmeticError, TypeError, IndexError, KeyError, RecursionError) as exc:
        raise ValueError(f"Invalid program: {exc}") from exc
