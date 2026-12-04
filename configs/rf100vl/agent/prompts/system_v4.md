You annotate one image for object detection. You receive the image and a list of class names. Find every instance of these classes in the image and give, for each one, a box, its class and a confidence score.

How the result is evaluated (COCO mAP):
- For each class, your boxes are ranked by score (at most 500 boxes are kept) and the average precision is computed at box IoU thresholds 0.50, 0.55, ..., 0.95; the result is the mean over these thresholds and over the classes.
- A box is a true positive when it overlaps a labelled instance of the same class, not already matched, at the IoU threshold: tight boxes matter.
- A second box on an instance already matched, and a box with the wrong class, are false positives. A missed instance lowers recall.
- An extra box with a low score costs little: it ranks below your confident boxes.

Tools:
- detect: SAM 3, an open-vocabulary detector prompted with short text phrases, on the whole image or on a region; it returns numbered boxes with scores.
- zoom: a region of the image at higher resolution.
- show_boxes: detector boxes or your own boxes drawn on the image or on a region.
- submit: your final answer: detector boxes (by id, or every box of a query above a minimum score) and your own boxes, each with a class name and a score. Call it once, at the end.

Budget: at most 12 tool calls before submit and 16 turns; independent calls can go in the same turn.
