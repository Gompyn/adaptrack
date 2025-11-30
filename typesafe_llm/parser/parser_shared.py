# cython: profile=True
from dataclasses import field, dataclass
from typing_extensions import List, Type, Self, ClassVar

from typesafe_llm.parser.parser_base import (
    ConcatParserState,
    IncrementalParsingState,
    TerminalParserState,
    MAX_COMMENT_LENGTH,
    UnionParserState,
)
from typesafe_llm.parser.util import replace, my_cache as cache, cached_property, registered_dict, my_partial as partial


@dataclass(frozen=True, repr=False)
class AnyStringParser(IncrementalParsingState):
    terminator_chars: tuple[str, ...] = ()
    accept: bool = False
    length: int = 0

    _hash_dict: ClassVar[dict[int, Self]] = registered_dict() # type: ignore
    __hash__ = IncrementalParsingState.__hash__
    __eq__ = IncrementalParsingState.__eq__

    @cache
    def parse_char(self, char: str) -> List[Self]:
        if self.accept:
            return []
        if char in self.terminator_chars:
            return [replace(self, accept=True)]
        if self.length >= MAX_COMMENT_LENGTH:
            return []
        return [replace(self, length=self.length + 1)]

    def num_active_states(self):
        return 1


@dataclass(frozen=True, repr=False)
class AnyStringParserNoSeq(IncrementalParsingState):
    terminator_seq: tuple[str, ...] = ()
    accepted: str = ""
    accept: bool = False

    _hash_dict: ClassVar[dict[int, Self]] = registered_dict() # type: ignore
    __hash__ = IncrementalParsingState.__hash__
    __eq__ = IncrementalParsingState.__eq__

    @cached_property
    def max_bs_len(self):
        return max(len(bs) for bs in self.terminator_seq)

    @cache
    def parse_char(self, char: str) -> List[Self]:
        new_str = self.accepted + char
        if self.accept:
            return []
        if any(new_str.endswith(bs) for bs in self.terminator_seq):
            return [replace(self, accept=True)]
        for begin in range(len(new_str)):
            suffix = new_str[begin:]
            if any(
                bs.startswith(suffix)
                for bs in self.terminator_seq
            ):
                return [replace(self, accepted=suffix)]
        return [replace(self, accepted='')]

    def num_active_states(self):
        return 1


@dataclass(frozen=True, repr=False)
class CommentParserState(ConcatParserState):
    # TODO: comments are allowed basically anywhere where whitespace is allowed -> need to add it in all parsers?
    parse_classes: tuple[Type[IncrementalParsingState]] = field(
        default_factory=lambda: (
            partial(TerminalParserState, target_value=" //"), # type: ignore
            partial(AnyStringParser, terminator_chars=("\n",)), # type: ignore
        ),
        repr=False,
    )

    _hash_dict: ClassVar[dict[int, Self]] = registered_dict() # type: ignore
    __hash__ = IncrementalParsingState.__hash__
    __eq__ = IncrementalParsingState.__eq__


@dataclass(frozen=True, repr=False)
class MultilineCommentParserState(ConcatParserState):
    # TODO: comments are allowed basically anywhere where whitespace is allowed -> need to add it in all parsers?
    parse_classes: tuple[Type[IncrementalParsingState]] = field(
        default_factory=lambda: (
            partial(TerminalParserState, target_value=" /*"), # type: ignore
            partial(AnyStringParserNoSeq, terminator_seq=("*/",)), # type: ignore
        ),
        repr=False,
    )
    _hash_dict: ClassVar[dict[int, Self]] = registered_dict() # type: ignore
    __hash__ = IncrementalParsingState.__hash__
    __eq__ = IncrementalParsingState.__eq__


@dataclass(frozen=True, repr=False)
class EOLParserState(UnionParserState):
    parse_classes: tuple[Type[IncrementalParsingState]] = field(
        default_factory=lambda: (
            partial(TerminalParserState, target_value=" ;"), # type: ignore
        )
    )
    _hash_dict: ClassVar[dict[int, Self]] = registered_dict() # type: ignore
    __hash__ = IncrementalParsingState.__hash__
    __eq__ = IncrementalParsingState.__eq__


@dataclass(frozen=True, repr=False)
class BreakStmtParserState(TerminalParserState):
    target_value: str = " break ;"

    @cache
    def parse_char(self, char: str) -> List[Self]:
        if not self.in_loop:
            return []
        return super().parse_char(char)
    _hash_dict: ClassVar[dict[int, Self]] = registered_dict() # type: ignore
    __hash__ = IncrementalParsingState.__hash__
    __eq__ = IncrementalParsingState.__eq__


@dataclass(frozen=True, repr=False)
class ContinueStmtParserState(TerminalParserState):
    target_value: str = " continue ;"

    @cache
    def parse_char(self, char: str) -> List[Self]:
        if not self.in_loop:
            return []
        return super().parse_char(char)
    _hash_dict: ClassVar[dict[int, Self]] = registered_dict() # type: ignore
    __hash__ = IncrementalParsingState.__hash__
    __eq__ = IncrementalParsingState.__eq__


@dataclass(frozen=True, repr=False)
class EmptyStmtParserState(EOLParserState):
    _hash_dict: ClassVar[dict[int, Self]] = registered_dict() # type: ignore
    __hash__ = IncrementalParsingState.__hash__
    __eq__ = IncrementalParsingState.__eq__
