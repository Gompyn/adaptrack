# cython: profile=True
from dataclasses import dataclass
from functools import partial
from frozendict import frozendict
from typing import TypeVar

sum_list = partial(sum, start=[])
fnr_dataclass = partial(dataclass, frozen=True, repr=False)

ALPHABET = set(chr(i) for i in range(ord("a"), ord("z") + 1))
ALPHABET.update(chr(i) for i in range(ord("A"), ord("Z") + 1))
DIGITS = set(str(i) for i in range(10))
WHITESPACE = {" ", "\t", "\n", "\r"}
NON_BREAKING_WHITESPACE = {" ", "\t"}


def union_dict(d1, d2, *args):
    """Return the combination of two or more dictionaries"""
    if args:
        return union_dict(d1, union_dict(d2, *args))
    ret = dict(d1).copy()
    ret.update(d2)
    return frozendict(ret)


def intersection_dict(d1, d2, *args):
    """Return the intersection of two or more dictionaries"""
    if args:
        return intersection_dict(d1, intersection_dict(d2, *args))
    return frozendict({k: v for k, v in d1.items() if k in d2 and d1[k] == d2[k]})


def update_keys(d1, d2):
    """Update the entries of d1 with the value of d2 iff d2 contains that value"""
    return frozendict({k: d2.get(k, v) for k, v in d1.items()})

import dataclasses
from functools import cache

@cache
def get_fields(cls: type) -> list[str]:
  return sorted(key for key, value in cls.__dataclass_fields__.items() if value._field_type is not dataclasses._FIELD_CLASSVAR and value._field_type is not dataclasses._FIELD_INITVAR) # type: ignore

T = TypeVar("T")
def replace(obj: T, /, **changes) -> T:
    changes_p = obj.__dict__.copy()
    unneeded = set(changes_p.keys()) - set(get_fields(obj.__class__))
    for key in unneeded:
        del changes_p[key]
    changes_p.update(changes)
    return obj.__class__(**changes_p)

CACHES = []
def my_cache(func):
    ret = cache(func)
    CACHES.append(ret)
    return ret

DICTS = []
def registered_dict():
    d = {}
    DICTS.append(d)
    return d

def my_cache_clear():
    for cache in CACHES:
        cache.cache_clear()
    for d in DICTS:
        d.clear()

from types import GenericAlias

_NOT_FOUND = object()

class cached_property:
    def __init__(self, func):
        self.func = func
        self.attrname = None
        self.__doc__ = func.__doc__

    def __set_name__(self, owner, name):
        if self.attrname is None:
            self.attrname = name
        elif name != self.attrname:
            raise TypeError(
                "Cannot assign the same cached_property to two different names "
                f"({self.attrname!r} and {name!r})."
            )

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        cache = instance.__dict__
        val = cache.get(self.attrname, _NOT_FOUND)
        if val is _NOT_FOUND:
            val = self.func(instance)
            cache[self.attrname] = val
        return val

    __class_getitem__ = classmethod(GenericAlias)

def wrap_exception(func):
    # return func
    from functools import wraps
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except (AttributeError, ValueError, NotImplementedError):
            return []
    return wrapper

from reprlib import recursive_repr
class my_partial:
    """New function with partial application of the given arguments
    and keywords.
    """

    __slots__ = "func", "args", "keywords", "__dict__", "__weakref__"

    def __new__(cls, func, /, *args, **keywords):
        if not callable(func):
            raise TypeError("the first argument must be callable")

        if hasattr(func, "func"):
            args = func.args + args
            keywords = {**func.keywords, **keywords}
            func = func.func

        self = super(my_partial, cls).__new__(cls)

        self.func = func
        self.args = args
        self.keywords = frozendict(keywords)
        return self

    def __call__(self, /, *args, **keywords):
        keywords = {**self.keywords, **keywords}
        return self.func(*self.args, *args, **keywords)

    @recursive_repr()
    def __repr__(self):
        qualname = type(self).__qualname__
        args = [repr(self.func)]
        args.extend(repr(x) for x in self.args)
        args.extend(f"{k}={v!r}" for (k, v) in self.keywords.items())
        if type(self).__module__ == "functools":
            return f"functools.{qualname}({', '.join(args)})"
        return f"{qualname}({', '.join(args)})"

    def __reduce__(self):
        return type(self), (self.func,), (self.func, self.args,
               self.keywords or None, self.__dict__ or None)

    def __hash__(self):
        return hash((self.__class__, self.func, self.args, self.keywords))

    def __eq__(self, other):
        if not isinstance(other, self.__class__):
            return False
        return (self.func, self.args, self.keywords) == (other.func, other.args, other.keywords)

    def __setstate__(self, state):
        if not isinstance(state, tuple):
            raise TypeError("argument to __setstate__ must be a tuple")
        if len(state) != 4:
            raise TypeError(f"expected 4 items in state, got {len(state)}")
        func, args, kwds, namespace = state
        if (not callable(func) or not isinstance(args, tuple) or
           (kwds is not None and not isinstance(kwds, dict)) or
           (namespace is not None and not isinstance(namespace, dict))):
            raise TypeError("invalid partial state")

        args = tuple(args) # just in case it's a subclass
        if kwds is None:
            kwds = {}
        elif type(kwds) is not dict: # XXX does it need to be *exactly* dict?
            kwds = dict(kwds)
        if namespace is None:
            namespace = {}

        self.__dict__ = namespace
        self.func = func
        self.args = args
        self.keywords = frozendict(kwds)
