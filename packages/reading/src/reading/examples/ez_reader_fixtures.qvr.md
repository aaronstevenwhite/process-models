---
title: "Fixtures for the E-Z Reader tests"
description: "A one-letter word and the draws of an event at their means, shared by the tests of the E-Z Reader events and simulation."
---

The tests of [the events of E-Z Reader](ez_reader_events.qvr.md) and of [its simulation](ez_reader_simulation.qvr.md) need the same two inputs, a word and a packet of draws at their means, and they import both from this page. The tests of [E-Z Reader](ez_reader.qvr.md) itself build their words inline, since this page imports that one for its `Word` family.

`fixture_word(center, predicted, failure)` returns a `Z.Word[1]`, the model's own record for a word of one letter, and the type checker thus establishes that a fixture has every field of a word. The word has log frequency zero, a mean integration time of 25 ms and a probability of one that a regression after a failure returns to the word itself. `unit_draws` returns the six numbers of one event as a record with the fields of the `Noise` packet of the events page. Its type is written out because that page imports this one, and so this page cannot import it.

Neither definition has an effect or a failure case, and the page has no tests of its own.

```qvr
import reading.examples.ez_reader as Z

#! A one-letter word at `center` with log frequency 0, predictability
#! `predicted` and rapid integration failure probability `failure`, as the
#! E-Z Reader examples' `Word[1]`.
export define fixture_word(center : Real, predicted : Real, failure : Real) : Z.Word[1] !{} =
    return {center = center, letters = [center], present = [true], log_frequency = 0.0, predictability = predicted, integration_mean = 25.0, rapid_failure = failure, return_to_source = 1.0}

#! The draws of an E-Z Reader event at their means: every gamma multiplier
#! is one, both uniform numbers are 0.5, and the landing error is zero.
export define unit_draws() : {lexical : Real, integration : Real, motor : Real, choice : Real, failure : Real, landing : Real} !{} =
    return {lexical = 1.0, integration = 1.0, motor = 1.0, choice = 0.5, failure = 0.5, landing = 0.0}
```
