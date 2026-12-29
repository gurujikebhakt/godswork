# Comparing numbers

Migrated here after I lost access to my college email upon graduation and could no longer access the original project. The Heart monitor file is an unfinished syntax sketch.

## New Python exercise

Compare two integers and handle ties explicitly. Save the example as `exercise.py` and run `python exercise.py` with Python 3.8 or later.

```python
def compare(a, b):
    if a == b:
        return 'Equal'
    return 'First is larger' if a > b else 'Second is larger'

assert compare(5, 5) == 'Equal'
assert compare(1, 2) == 'Second is larger'
print(compare(9, 4))
```

Expected output is `First is larger`.
