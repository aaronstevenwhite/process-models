---
title: "Text and regions"
description: "Represents a text as regions of character positions in reading order and finds the region or word at a position."
---

An eye tracker reports a character position and a self-paced task reports a button press, but an analysis is stated over units of the text such as words or phrases. This module represents a text as a sequence of such units, which it holds on one tensor axis in reading order, and finds the unit, and its word if it has one, at a character position.

## Texts and regions

A `Text[Count]` has a direction of reading and `Count` regions, which it holds on one tensor axis as a `Region[Fin Count]`. A `Region` has an identifier `ident`, an optional word identifier `word`, and the integer character positions from `start` up to but not including `stop`, that is, the half-open interval $[\mathit{start}, \mathit{stop})$.

A region is whatever unit an analysis uses, such as a word, a phrase or the critical part of a sentence. Since the word identifier is optional, a script that does not mark word boundaries can be divided into regions without a decision about where its words are.

Place the regions along the axis in reading order, and number them in that order. A later region then has a larger number in both left-to-right and right-to-left text, though its character positions are smaller in right-to-left text. [`reading.fixations`](reading/fixations.qvr.md) relies on this numbering when it compares the region of a fixation with a target region. The types do not enforce the numbering, the order along the axis or $\mathit{start} < \mathit{stop}$, and a region whose `stop` is at most its `start` contains no position.

`region_of[Count]` returns the first region along the axis whose interval contains the position, or `D.None` when no region does. It evaluates the half-open interval at every region, which gives a mask over the axis, and it takes the smallest index at which the mask holds, so that when regions overlap the earlier one in reading order is returned.

`word_of[Count]` returns the word of that region. Its result is `D.None` both when no region contains the position and when the region found has no word, and so it cannot be used to tell these cases apart. Neither function consults the direction of the text, and neither has an effect.

```qvr
import std.data as D

export family Direction : Type
    constructor LeftToRight : Direction
    constructor RightToLeft : Direction

export record Region {ident : Int, start : Int, stop : Int, word : D.Option[Int]}
export family Text[Count : Nat] : Type = {direction : Direction, regions : Region[Fin Count]}

#! The first region in reading order whose interval holds the position.
export define region_of[Count : Nat](text : Text[Count], position : Int) : D.Option[Region] !{} =
    let inside = map(text.regions, region -> region.start <= position && position < region.stop)
    if sum(real(inside)) == 0.0 then
        return D.None
    else
        let first = min(select(inside, for k : Fin Count. int(k), length(text.regions)))
        return D.Some(text.regions[first])

export define word_of[Count : Nat](text : Text[Count], position : Int) : D.Option[Int] !{} =
    let member <- region_of[Count](text, position)
    case member
        D.None =>
            return D.None
        D.Some(region) =>
            return region.word

```

The remaining modules cover what is measured and what is modeled.

- [`reading.paradigms`](reading/paradigms.qvr.md) describes displays that depend on where the person is looking.
- [`reading.fixations`](reading/fixations.qvr.md) computes the standard eye-movement measures, and [`reading.selfpaced`](reading/selfpaced.qvr.md) scores the reading times of a self-paced trial.
- [`reading.links`](reading/links.qvr.md) gives spillover predictors and averages over readers.
- [`reading.sequences`](reading/sequences.qvr.md) scores where and for how long a person fixates.
- [`reading.targeting`](reading/targeting.qvr.md), [`reading.activation`](reading/activation.qvr.md), and [`reading.jumps`](reading/jumps.qvr.md) provide parts of models that generate the fixations.

## Examples

The first test builds a right-to-left text whose first region covers positions 6 to 8 and has no word, and whose second region covers positions 1 to 4 and has word 7. It checks three lookups: position 8 is in the first region, position 5 lies between the two regions and is in neither, and position 6 has a region but no word.

```qvr
define region_fixture() : Bool !{} =
    let before : Region = {ident = 0, start = 6, stop = 9, word = D.None}
    let after : Region = {ident = 1, start = 1, stop = 5, word = D.Some(7)}
    let text : Text[2] = {direction = RightToLeft, regions = [before, after]}
    let first <- region_of[2](text, 8)
    let gap <- region_of[2](text, 5)
    let anonymous <- word_of[2](text, 6)
    case (first, gap, anonymous)
        (D.Some(region), D.None, D.None) =>
            return region.ident == 0
        _ =>
            return false

test "regions respect the text intervals and need no word identifier" =
    expect region_fixture()
```

Regions may overlap, as when a critical region lies inside a phrase that is also analyzed. In the text of the second test, position 7 lies in both the first and the third region, and the test checks that it is assigned to the first. The same test checks the two ends of the interval, since position 6 belongs to the first region and position 9 to none, and it checks that a text with no regions returns `D.None`.

```qvr
define overlap_fixture() : Bool !{} =
    let first : Region = {ident = 0, start = 6, stop = 9, word = D.None}
    let second : Region = {ident = 1, start = 1, stop = 5, word = D.Some(7)}
    let third : Region = {ident = 2, start = 7, stop = 8, word = D.Some(8)}
    let text : Text[3] = {direction = RightToLeft, regions = [first, second, third]}
    let empty : Text[0] = {direction = LeftToRight, regions = for i : Fin 0. first}
    let inner <- region_of[3](text, 7)
    let start <- region_of[3](text, 6)
    let stop <- region_of[3](text, 9)
    let nothing <- region_of[0](empty, 0)
    let worded <- word_of[3](text, 3)
    case (inner, start, stop, nothing, worded)
        (D.Some(a), D.Some(b), D.None, D.None, D.Some(w)) =>
            return a.ident == 0 && b.ident == 0 && w == 7
        _ =>
            return false

test "the first containing region wins, with its start included and its stop excluded" =
    expect overlap_fixture()
```

These tests support the stated behavior for the positions they try. The type checker establishes that the result of each lookup is optional and that a text passed to a lookup at `Count` has `Count` regions, and it establishes nothing about which region is found.

## Package references

- Engbert, R., & Krügel, A. (2010). Readers use Bayesian estimation for eye movement control. *Psychological Science*, 21(3), 366–371. [doi:10.1177/0956797610362060](https://doi.org/10.1177/0956797610362060)
  Cited in [`reading.targeting`](reading/targeting.qvr.md).
- Engbert, R., Nuthmann, A., Richter, E. M., & Kliegl, R. (2005). SWIFT: A dynamical model of saccade generation during reading. *Psychological Review*, 112(4), 777–813. [doi:10.1037/0033-295X.112.4.777](https://doi.org/10.1037/0033-295X.112.4.777)
  Cited in [`reading.activation`](reading/activation.qvr.md), [`reading.targeting`](reading/targeting.qvr.md), and [the SWIFT model example](reading/examples/swift.qvr.md).
- Just, M. A., Carpenter, P. A., & Woolley, J. D. (1982). Paradigms and processes in reading comprehension. *Journal of Experimental Psychology: General*, 111(2), 228–238. [doi:10.1037/0096-3445.111.2.228](https://doi.org/10.1037/0096-3445.111.2.228)
  Cited in [`reading.links`](reading/links.qvr.md) and [`reading.selfpaced`](reading/selfpaced.qvr.md).
- McConkie, G. W., & Rayner, K. (1975). The span of the effective stimulus during a fixation in reading. *Perception & Psychophysics*, 17(6), 578–586. [doi:10.3758/BF03203972](https://doi.org/10.3758/BF03203972)
  Cited in [`reading.paradigms`](reading/paradigms.qvr.md).
- McConkie, G. W., Kerr, P. W., Reddix, M. D., & Zola, D. (1988). Eye movement control during reading: I. The location of initial eye fixations on words. *Vision Research*, 28(10), 1107–1118. [doi:10.1016/0042-6989(88)90137-X](https://doi.org/10.1016/0042-6989(88)90137-X)
  Cited in [`reading.targeting`](reading/targeting.qvr.md).
- Rayner, K. (1975). The perceptual span and peripheral cues in reading. *Cognitive Psychology*, 7(1), 65–81. [doi:10.1016/0010-0285(75)90005-5](https://doi.org/10.1016/0010-0285(75)90005-5)
  Cited in [`reading.paradigms`](reading/paradigms.qvr.md).
- Rayner, K. (1998). Eye movements in reading and information processing: 20 years of research. *Psychological Bulletin*, 124(3), 372–422. [doi:10.1037/0033-2909.124.3.372](https://doi.org/10.1037/0033-2909.124.3.372)
  Cited in [`reading.fixations`](reading/fixations.qvr.md).
- Reichle, E. D., Warren, T., & McConnell, K. (2009). Using E-Z Reader to model the effects of higher level language processing on eye movements during reading. *Psychonomic Bulletin & Review*, 16(1), 1–21. [doi:10.3758/PBR.16.1.1](https://doi.org/10.3758/PBR.16.1.1)
  Cited in [the E-Z Reader example](reading/examples/ez_reader.qvr.md), [its events](reading/examples/ez_reader_events.qvr.md), and [its simulation](reading/examples/ez_reader_simulation.qvr.md).
- Seelig, S. A., Rabe, M. M., Malem-Shinitski, N., Risse, S., Reich, S., & Engbert, R. (2020). Bayesian parameter estimation for the SWIFT model of eye-movement control during reading. *Journal of Mathematical Psychology*, 95, 102313. [doi:10.1016/j.jmp.2019.102313](https://doi.org/10.1016/j.jmp.2019.102313) Preprint: [arXiv:1901.11110v3](https://arxiv.org/abs/1901.11110v3)
  Cited in [`reading.activation`](reading/activation.qvr.md), [`reading.targeting`](reading/targeting.qvr.md), [the SWIFT model example](reading/examples/swift.qvr.md), [its counters](reading/examples/swift_counters.qvr.md), and [its likelihood](reading/examples/swift_likelihood.qvr.md).

### Software

- The joint score of a location and a duration in [`reading.sequences`](reading/sequences.qvr.md) follows the [fixation likelihood](https://github.com/aaronstevenwhite/parser-linking/blob/v0.1.0/packages/response_models/response_models/likelihood.qvr.md#fixation-choices) in Parser Linking.
