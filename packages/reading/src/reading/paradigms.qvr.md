---
title: "Gaze-contingent displays"
description: "Visible character ranges in the moving-window paradigm for either reading direction, and preview status in the boundary paradigm."
---

The analysis of a gaze-contingent experiment needs to know which characters a reader could see during a fixation and whether a preview had already been replaced. In such an experiment the display changes with the reader's gaze, so that the experimenter controls where information can be obtained from the text. This module describes the display in two such paradigms.

## The moving window

In the moving-window paradigm ([McConkie and Rayner, 1975, p. 579](https://doi.org/10.3758/BF03203972)), characters are visible only near the gaze and the rest of the text is masked. Let the window extend $a$ character positions backward and $b$ forward in the direction of reading, and let $e$ be the last position of the line. At gaze $g$, the visible positions run from $\max(0, g - a)$ to $\min(e, g + b)$ in left-to-right text and from $\max(0, g - b)$ to $\min(e, g + a)$ in right-to-left text, since reading forward is toward smaller positions there.

`moving_window(direction, gaze, backward, forward, end)` returns these two positions as a `Window`, whose `low` and `high` are both visible. This differs from a [`Region`](../reading.qvr.md), whose `stop` is excluded. The direction is a `Direction` of that module, either `R.LeftToRight` or `R.RightToLeft`.

The extents are counted in character positions, and so they include the spaces between words. When the whole window falls outside the line, `low` exceeds `high` and no position is visible.

## The boundary

In the boundary paradigm ([Rayner, 1975](https://doi.org/10.1016/0010-0285(75)90005-5)), a word is replaced by a preview until the eyes cross an invisible boundary. `before_boundary[Fixation](direction, fixations, boundary)` states whether the preview is still shown, given the positions fixated so far. The preview is gone once any fixation has landed at or beyond the boundary in the direction of reading. A regression back across the boundary thus does not restore the preview, and with no fixations the preview is shown.

`before_boundary` takes the direction of reading, as `moving_window` does. In left-to-right text, the preview is shown while no fixated position is greater than or equal to the boundary. In right-to-left text, where reading proceeds toward smaller positions, it is shown while no fixated position is less than or equal to the boundary.

Neither function has an effect or a failure case, and neither checks that an extent or a position is nonnegative. The block below defines the `Window` record and the two functions.

```qvr
import reading as R

export record Window {low : Int, high : Int}

export define moving_window(
    direction : R.Direction, gaze : Int, backward : Int, forward : Int, end : Int,
) : Window !{} =
    case direction
        R.LeftToRight =>
            return {low = max(0, gaze - backward), high = min(end, gaze + forward)}
        R.RightToLeft =>
            return {low = max(0, gaze - forward), high = min(end, gaze + backward)}

export define before_boundary[Fixation : Nat](
    direction : R.Direction, fixations : Int[Fin Fixation], boundary : Int,
) : Bool !{} =
    case direction
        R.LeftToRight =>
            return sum(real(fixations >= boundary)) == 0.0
        R.RightToLeft =>
            return sum(real(fixations <= boundary)) == 0.0
```

## Examples

The first test places the gaze at position 20 on a line that ends at position 60, with a window of 3 positions backward and 14 forward. The window covers 17 to 34 when reading left to right and 6 to 23 when reading right to left. With the boundary at 40, a fixation at 39 leaves the preview in place and a fixation at 40 removes it.

```qvr
define visibility_example() : Bool !{} =
    let window <- moving_window(R.LeftToRight, 20, 3, 14, 60)
    let mirrored <- moving_window(R.RightToLeft, 20, 3, 14, 60)
    let preview <- before_boundary[2](R.LeftToRight, [20, 39], 40)
    let revealed <- before_boundary[2](R.LeftToRight, [20, 40], 40)
    return window.low == 17 && window.high == 34 && mirrored.low == 6 && mirrored.high == 23 && preview && not revealed

test "visibility follows gaze and the direction of the display" =
    expect visibility_example()
```

Neither end of the line limits the window in the first test, and it checks the boundary in left-to-right text only. The three tests in the block below cover the remaining cases.

The second test covers the history of fixations in left-to-right text. Before any fixation the preview is shown, and a regression to position 39 after a fixation at 40 does not bring it back. The third test checks the boundary in right-to-left text, where a fixation at 45 leaves a preview at 40 in place and a fixation at 40 removes it for the rest of the trial.

The fourth test places the gaze at positions 2 and 58 of a line that ends at position 60, with 3 characters visible behind the gaze and 14 ahead of it. The window is then cut off at 0 and at 60: it spans 0 to 16 and 55 to 60 in left-to-right text, and 0 to 5 and 44 to 60 in right-to-left text.

```qvr
define boundary_history() : Bool !{} =
    let empty <- before_boundary[0](R.LeftToRight, for i : Fin 0. 0, 40)
    let returned <- before_boundary[3](R.LeftToRight, [20, 40, 39], 40)
    return empty && not returned

test "the preview is shown before any fixation and stays removed after a regression" =
    expect boundary_history()

define right_to_left_boundary() : Bool !{} =
    let shown <- before_boundary[2](R.RightToLeft, [60, 45], 40)
    let crossed <- before_boundary[2](R.RightToLeft, [60, 40], 40)
    let returned <- before_boundary[3](R.RightToLeft, [60, 39, 41], 40)
    let empty <- before_boundary[0](R.RightToLeft, for i : Fin 0. 0, 40)
    return shown && not crossed && not returned && empty

test "in right-to-left text the preview is removed once a fixation reaches smaller positions" =
    expect right_to_left_boundary()

define clipped_windows() : Bool !{} =
    let start <- moving_window(R.LeftToRight, 2, 3, 14, 60)
    let finish <- moving_window(R.LeftToRight, 58, 3, 14, 60)
    let mirrored_start <- moving_window(R.RightToLeft, 2, 3, 14, 60)
    let mirrored_finish <- moving_window(R.RightToLeft, 58, 3, 14, 60)
    return start.low == 0 && start.high == 16 && finish.low == 55 && finish.high == 60 && mirrored_start.low == 0 && mirrored_start.high == 5 && mirrored_finish.low == 44 && mirrored_finish.high == 60

test "the window is cut off at both ends of the line in either direction" =
    expect clipped_windows()
```

## References

- McConkie, G. W., & Rayner, K. (1975). The span of the effective stimulus during a fixation in reading. *Perception & Psychophysics*, 17(6), 578–586. [doi:10.3758/BF03203972](https://doi.org/10.3758/BF03203972)
- Rayner, K. (1975). The perceptual span and peripheral cues in reading. *Cognitive Psychology*, 7(1), 65–81. [doi:10.1016/0010-0285(75)90005-5](https://doi.org/10.1016/0010-0285(75)90005-5)
