# Image prompts for the 17 gestures

Generate these one at a time, not as a grid — image models lose finger counts
badly when asked for multiple hands in one picture.

**Paste the STYLE block first, then one GESTURE line.** The style block keeps
every icon consistent so they sit together on a page; the gesture line is where
accuracy comes from, which is why each one spells out the state of all five
fingers rather than naming the gesture and hoping.

---

## STYLE BLOCK (prepend to every prompt)

```
Flat vector icon of a human hand, minimal line-art style, clean even stroke
weight, rounded line caps, single soft teal accent (#2E9E8F) on a plain white
background, no gradients, no shadows, no text, no watermark. Front-facing view,
hand centred, wrist at the bottom of the frame, fingers clearly separated and
individually countable. Square 1:1 composition, generous margin. Simple,
diagrammatic and unambiguous, like a medical or instructional pictogram.
```

---

## ONE-HANDED (12)

```
1. OPEN PALM — a right hand facing the viewer with ALL FIVE fingers fully
   extended and spread apart: thumb out to the side, index, middle, ring and
   little finger all straight and separated. Palm flat toward the camera.

2. FIST — a right hand closed into a fist. Index, middle, ring and little
   fingers are folded down into the palm, knuckles facing the viewer. The thumb
   lies flat along the OUTSIDE of the folded fingers, not raised. Held upright
   and neutral, NOT a thumbs-up.

3. POINT — a right hand with ONLY the index finger extended, pointing straight
   up. Middle, ring and little fingers are curled into the palm. Thumb rests
   against the side of the index finger.

4. OK — a right hand where the thumb tip and index fingertip touch to form a
   closed circle. The middle, ring and little fingers are all straight and
   extended upward, fanned slightly apart. Exactly three straight fingers plus
   the circle.

5. PEACE — a right hand with EXACTLY TWO fingers extended: index and middle,
   straight up and spread into a clear V. Ring and little fingers folded into
   the palm, thumb folded across them.

6. THUMBS UP — a right hand closed into a fist with ONLY the thumb extended,
   pointing straight UP and standing clearly away from the fist. Index, middle,
   ring and little fingers folded tightly into the palm.

7. THUMBS DOWN — the same closed fist with ONLY the thumb extended, pointing
   straight DOWN and standing clearly away from the fist. The whole hand is
   inverted. Four fingers folded into the palm.

8. ROCK ON — a right hand with EXACTLY TWO fingers extended: the index finger
   and the little finger, both straight up. The middle and ring fingers are
   folded down into the palm and the thumb folds across them. The classic horns
   sign.

9. CALL ME — a right hand with EXACTLY TWO fingers extended: the thumb pointing
   up and out, and the little finger pointing down and out, forming a telephone
   handset shape. Index, middle and ring fingers folded into the palm.

10. THREE — a right hand with EXACTLY THREE fingers extended: index, middle and
    ring, all straight up and slightly separated. The little finger is folded
    into the palm and the thumb folds across it.

11. FOUR — a right hand with EXACTLY FOUR fingers extended: index, middle, ring
    and little finger, all straight up and held together. The thumb is folded
    flat across the palm. No thumb visible from the front.

12. GUN — a right hand forming an L shape: the index finger extended straight
    forward horizontally and the thumb extended straight up vertically, at
    roughly a right angle to each other. Middle, ring and little fingers folded
    into the palm.
```

## TWO-HANDED (5)

```
13. PRAYER — two hands pressed flat together palm to palm, fingers straight and
    pointing upward, thumbs alongside. Symmetrical, held vertically in front of
    the chest. Both hands identical mirror images.

14. HEART — two hands angled toward each other forming a heart shape: the two
    index fingers curve down to meet at a point at the BOTTOM, and the two
    thumbs meet at the TOP, enclosing a clear heart-shaped opening between them.
    The remaining fingers are curled behind.

15. TIME OUT — two flat hands forming a letter T: one hand held vertically with
    the palm facing sideways and fingers pointing up, the second hand laid
    horizontally flat across the TOP of the first hand's fingertips. Clear T
    shape.

16. FRAME — two hands each making an L shape with thumb and index finger
    extended. One L is at the TOP-LEFT corner and the other, rotated 180
    degrees, at the BOTTOM-RIGHT corner, so together they outline an empty
    rectangle between them, like framing a photograph.

17. CROSS — two hands each with only the index finger extended, the two
    forearms crossed over each other at the wrists to form a clear letter X.
    All other fingers folded into the palms.
```

---

## If a gesture comes out wrong

Hands are the classic weak point of image generators, and the failure is almost
always the **finger count**. When one is wrong:

* **Say the number twice.** "EXACTLY TWO fingers extended — the index and the
  little finger, and no others" works far better than naming the sign.
* **Name what must be folded**, not just what is raised. Models add fingers when
  the folded ones go unmentioned.
* **Avoid the popular name** if it keeps failing. "Rock On" and "Call Me" carry
  strong photographic associations that pull the model away from clean line-art;
  describing the geometry alone often fixes it.
* **Drop to a silhouette.** Adding "solid single-colour silhouette of a hand, no
  interior detail" gives a much higher hit rate, and reads perfectly at icon
  size.

Two-handed signs are the hardest — expect several attempts for Heart and Frame.

## A cheaper alternative worth considering

For UI icons you do not actually need generated art. The
[Noto Emoji](https://github.com/googlefonts/noto-emoji) set (Apache-2.0) already
contains accurate, consistent glyphs for most of these — 👍 👎 ✌️ 🤘 🤙 👌 ✊ 🖐️ ☝️
🙏 — and they are free to redistribute. Generating only the handful with no emoji
equivalent (Frame, Time Out, Cross, Three, Four) saves a lot of retries and
guarantees the common ones are correct.
