# Motion Study: guide for agents

Each clip in the library is one video of one person, processed into joint positions over time.

## Reading a clip

1. `list_motions` shows the clips. Refer to a clip by its id or title.
2. `describe_motion` gives the clip's duration, frame rate, joints, skeleton edges, coordinate axes, limits and how many frames have 3D positions. Read it before answering.
3. `get_positions` returns a table: one row per frame, the time `t` in seconds, then `x y z` in metres for each requested joint. A blank cell means that joint is unavailable in that frame. Ask for only the joints and interval you need. Use `every` to thin long intervals, then zoom in.
4. `show_moment` moves the user's open app to a time and highlights joints, and leaves a marker on its timeline. Use it for the moment your answer refers to, with a short note, so the user can check it against the video.

## Coordinates

- Units are metres, stored to 0.1 mm. That is storage resolution, not accuracy.
- Origin is the hip midpoint and moves with the body. x = image right, y = up (the camera's up), z = toward the camera.
- `head` is the midpoint between the ears.
- The app's optional **Smooth overlay** affects only the displayed 2D skeleton. `get_positions`, exported files and the 3D reconstruction retain their original coordinates; use those values for calculations.
- Joint angles are computed from three joints, for example right elbow = angle between (right_shoulder − right_elbow) and (right_wrist − right_elbow).

## What the data cannot answer

- Travel distance, speed through space, jump height, or anything needing the body's position in the room: positions are hip-relative.
- Ground contact, forces, foot loading, balance or injury risk: there is no floor, force or muscle data.
- Anything about a second person.
- If `describe_motion` reports no 3D frames, no 3D model was connected. Only 2D pixel positions (`include_2d`) exist; say so rather than estimating depth.

Say which joints, frames and calculation an answer used. When a question needs evidence the data does not have, say what is missing.
