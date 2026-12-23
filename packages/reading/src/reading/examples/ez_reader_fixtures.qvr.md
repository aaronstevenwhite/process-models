---
title: "Fixtures for the E-Z Reader tests"
description: "A one-letter word and the draws of an event at their means, shared by the tests of the three E-Z Reader pages."
---

The tests of [E-Z Reader](ez_reader.qvr.md), [its events](ez_reader_events.qvr.md) and [its simulation](ez_reader_simulation.qvr.md) import the two definitions below. The return types are written out as records because this page cannot import the pages that import it.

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
