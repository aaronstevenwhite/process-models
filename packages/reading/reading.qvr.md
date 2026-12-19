---
title: "Text and regions"
description: "Represents a text as regions of character positions in reading order and finds the region or word at a position."
---

Experiments on reading record when a person looks at, or asks for, each part of a text. This module represents the text. A `Text` has a direction of reading and a list of regions, each of which covers the character positions from `start` up to but not including `stop`.

A region is whatever unit an analysis uses, such as a word, a phrase, or the critical part of a sentence, and it may carry the identifier of a word. A script that does not mark word boundaries can thus be divided into regions without deciding where its words are. Regions are numbered in reading order, so a later region has a larger number in both left-to-right and right-to-left text, while its character positions are smaller in the latter.

`region_of` returns the first region that contains a position, if any, and `word_of` that region's word. The regions are a list of records that differ in whether they carry a word, and the search is `std.data.find` with the half-open interval as its predicate. The remaining modules cover what is measured and modeled.

- [`reading.fixations`](reading/fixations.qvr.md) computes the standard eye-movement measures, and [`reading.selfpaced`](reading/selfpaced.qvr.md) the clock of a self-paced experiment.
- [`reading.paradigms`](reading/paradigms.qvr.md) describes displays that depend on where the person is looking.
- [`reading.links`](reading/links.qvr.md) gives spillover predictors and averages over readers.
- [`reading.sequences`](reading/sequences.qvr.md) scores where and for how long a person fixates.
- [`reading.activation`](reading/activation.qvr.md), [`reading.targeting`](reading/targeting.qvr.md), and [`reading.jumps`](reading/jumps.qvr.md) provide parts of models that generate the fixations.

```qvr
import std.data as D

export family Direction : Type
    constructor LeftToRight : Direction
    constructor RightToLeft : Direction

export record Region {ident : Int, start : Int, stop : Int, word : D.Option[Int]}
export record Text {direction : Direction, regions : D.List[Region]}

export define region_of(text : Text, position : Int) : D.Option[Region] !{} =
    D.find[Region](contains, text.regions)
where
    define contains(region : Region) : Bool !{} =
        return region.start <= position && position < region.stop

export define word_of(text : Text, position : Int) : D.Option[Int] !{} =
    let member <- region_of(text, position)
    case member
        D.None =>
            return D.None
        D.Some(region) =>
            return region.word
```

## Example

In a right-to-left text, the first region covers positions 6 to 8 and the second 1 to 4. Position 8 is in the first region. Position 5 lies between the two, in neither.

```qvr
define region_fixture() : Bool !{} =
    let text : Text = {direction = RightToLeft, regions = D.Cons({ident = 0, start = 6, stop = 9, word = D.None}, D.Cons({ident = 1, start = 1, stop = 5, word = D.Some(7)}, D.Nil))}
    let first <- region_of(text, 8)
    let gap <- region_of(text, 5)
    let anonymous <- word_of(text, 6)
    case (first, gap, anonymous)
        (D.Some(region), D.None, D.None) =>
            return region.ident == 0
        _ =>
            return false

test "regions respect the text intervals and need no word identifier" =
    expect region_fixture()
```

Regions may overlap, as when a critical region lies inside a phrase that is also analyzed. The first region in the list then wins. In the text below, position 7 lies in the first and third regions and is assigned to the first. A region contains its start and excludes its stop, so position 6 belongs to the first region and position 9 to none.

```qvr
define overlap_fixture() : Bool !{} =
    let first : Region = {ident = 0, start = 6, stop = 9, word = D.None}
    let second : Region = {ident = 1, start = 1, stop = 5, word = D.Some(7)}
    let third : Region = {ident = 2, start = 7, stop = 8, word = D.Some(8)}
    let text : Text = {direction = RightToLeft, regions = D.Cons(first, D.Cons(second, D.Cons(third, D.Nil)))}
    let inner <- region_of(text, 7)
    let start <- region_of(text, 6)
    let stop <- region_of(text, 9)
    let nothing <- region_of({direction = LeftToRight, regions = D.Nil}, 0)
    case (inner, start, stop, nothing)
        (D.Some(a), D.Some(b), D.None, D.None) =>
            return a.ident == 0 && b.ident == 0
        _ =>
            return false

test "the first containing region wins, with its start included and its stop excluded" =
    expect overlap_fixture()
```
