---
title: "Gaze-contingent displays"
description: "Visible letter ranges in the moving-window paradigm and preview status in the boundary paradigm, for either reading direction."
---

In some experiments, the text on the screen changes with the reader's gaze. Where a reader can obtain information from the text is then under the control of the experimenter. This module describes two such paradigms.

In the moving-window paradigm ([McConkie & Rayner, 1975](https://doi.org/10.3758/BF03203972)), letters are visible only near the gaze, and the rest of the text is masked. Let the window extend $a$ letters backward and $b$ forward in the direction of reading. At gaze $g$, the visible positions are $g - a$ to $g + b$ in left-to-right text and $g - b$ to $g + a$ in right-to-left text, cut off at the ends of the line. `moving_window` returns the first and last visible position.

In the boundary paradigm ([Rayner, 1975](https://doi.org/10.1016/0010-0285(75)90005-5)), a word is replaced by a preview until the eyes cross an invisible boundary. `before_boundary` states whether the preview is still shown, given the positions fixated so far. The preview is gone once any fixation has reached the boundary, so the function counts the fixations at or beyond it, and a regression back across the boundary does not restore the preview. With no fixations, the preview is shown.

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

export define before_boundary[Fixation : Nat](fixations : Int[Fin Fixation], boundary : Int) : Bool !{} =
    return sum(real(fixations >= boundary)) == 0.0
```

## Examples

At position 20, a window of 3 letters backward and 14 forward covers 17 to 34 when reading left to right and 6 to 23 when reading right to left. With the boundary at 40, a fixation at 39 leaves the preview in place, and one at 40 removes it.

```qvr
define visibility_example() : Bool !{} =
    let window <- moving_window(R.LeftToRight, 20, 3, 14, 60)
    let mirrored <- moving_window(R.RightToLeft, 20, 3, 14, 60)
    let preview <- before_boundary[2]([20, 39], 40)
    let revealed <- before_boundary[2]([20, 40], 40)
    return window.low == 17 && window.high == 34 && mirrored.low == 6 && mirrored.high == 23 && preview && not revealed

test "visibility follows gaze and the direction of the display" =
    expect visibility_example()
```

Before any fixation the preview is shown. A regression to position 39 after a fixation at 40 does not bring it back.

```qvr
define boundary_history() : Bool !{} =
    let empty <- before_boundary[0](for i : Fin 0. 0, 40)
    let returned <- before_boundary[3]([20, 40, 39], 40)
    return empty && not returned

test "the preview is shown before any fixation and stays removed after a regression" =
    expect boundary_history()
```

## References

- McConkie, G. W., & Rayner, K. (1975). The span of the effective stimulus during a fixation in reading. *Perception & Psychophysics*, 17(6), 578–586. [doi:10.3758/BF03203972](https://doi.org/10.3758/BF03203972)
- Rayner, K. (1975). The perceptual span and peripheral cues in reading. *Cognitive Psychology*, 7(1), 65–81. [doi:10.1016/0010-0285(75)90005-5](https://doi.org/10.1016/0010-0285(75)90005-5)
