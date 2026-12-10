#!/usr/bin/env python3
"""conf_merge.py - add settings a newer example has to a user's settings file, at their defaults.

    python3 conf_merge.py <example file> <settings file>

Settings files (driver.txt, handtracking.conf) are copied from their example once and then kept, so settings added
by later updates were missing from them: they worked at their defaults, but nobody could see or tune them. This adds
every setting the example has and the file doesn't, with the comment lines that describe it in the example, next to
the setting it follows in the example (or under its section's heading), so it shows up where it belongs.

Nothing else changes: values (the user's choices) are left alone, and a setting the user commented out counts as
there. A setting the example has commented out ("# key = value", an optional one) is added commented out too.
The file's own line endings are kept. Prints one line naming what was added (nothing when there was nothing to add).
Standard library only (it runs on the Frame and from the PC installer).
"""
import os
import re
import sys

KEY = re.compile(r'^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$')
COMMENTED_KEY = re.compile(r'^\s*#\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$')
HEADER = re.compile(r'^\s*#\s*---\s*(.*?)\s*-*\s*$')


def key_of(line):
    """The setting a line holds: (key, commented) or (None, None). A commented line counts only when its value
    looks like a value (one word, or numbers; a note after two spaces is ignored), so prose such as
    "# key = how much ..." isn't taken for one."""
    m = KEY.match(line)
    if m and not line.lstrip().startswith('#'):
        return m.group(1), False
    m = COMMENTED_KEY.match(line)
    if m and not HEADER.match(line):
        v = re.split(r'\s{2,}', m.group(2))[0]  # "# key = 100   (unset: ...)": the value, then a note
        if v and (re.fullmatch(r'\S+', v) or re.fullmatch(r'[-+0-9.,\s]+', v)) and len(v) <= 60:
            return m.group(1), True
    return None, None


def header_of(line):
    m = HEADER.match(line)
    return m.group(1).strip() if m and m.group(1).strip() else None


def is_comment(line):
    return line.lstrip().startswith('#')


def merge(example_text, user_text):
    """Returns (new user text, keys added)."""
    nl = '\r\n' if user_text.count('\r\n') * 2 > user_text.count('\n') else '\n'  # the file's usual ending
    ex = example_text.replace('\r\n', '\n').split('\n')
    user = user_text.replace('\r\n', '\n').split('\n')
    trailing_nl = user_text.endswith('\n')
    if trailing_nl and user and user[-1] == '':
        user.pop()

    def user_header(title):
        for i, line in enumerate(user):
            if header_of(line) == title:
                return i
        return None

    present = {}
    for i, line in enumerate(user):
        k, _ = key_of(line)
        if k:
            present.setdefault(k, i)
    added = []
    anchor = None        # index in `user` after which the next missing setting goes
    section = None       # the example's current section (header line), for a file that lacks it
    for i, line in enumerate(ex):
        h = header_of(line)
        if h:
            section = line
            j = user_header(h)
            if j is None:
                anchor = None
            else:
                # After the heading and the comment lines that introduce the section.
                while j + 1 < len(user) and is_comment(user[j + 1]) and not key_of(user[j + 1])[0] \
                        and not header_of(user[j + 1]):
                    j += 1
                anchor = j
            continue
        k, _ = key_of(line)
        if not k:
            continue
        if k in present:
            anchor = present[k]
            continue
        # The comment lines right above it in the example describe it.
        doc = []
        j = i - 1
        while j >= 0 and is_comment(ex[j]) and not key_of(ex[j])[0] and not header_of(ex[j]):
            doc.insert(0, ex[j])
            j -= 1
        block = doc + [line]
        if anchor is None:
            # No place for it yet: the end of the file, under the section's heading.
            if user and user[-1].strip():
                user.append('')
            if section and (not user or header_of(section) != header_of(user[-1] if user else '')):
                user.append(section)
            anchor = len(user) - 1
        elif doc and user[anchor].strip():
            block = [''] + block  # its own paragraph
        user[anchor + 1:anchor + 1] = block
        for key, pos in present.items():
            if pos > anchor:
                present[key] += len(block)
        anchor += len(block)
        added.append(k)
        present[k] = anchor
    text = nl.join(user) + (nl if trailing_nl or added else '')
    return text, added


def merge_file(example, target):
    """Update a settings file and return a status line if any settings were added."""
    if not (os.path.isfile(example) and os.path.isfile(target)):
        return ''
    with open(example, encoding='utf-8', newline='') as f:
        ex = f.read()
    with open(target, encoding='utf-8', newline='') as f:
        old = f.read()
    new, added = merge(ex, old)
    if added and new != old:
        tmp = os.fspath(target) + '.tmp'
        with open(tmp, 'w', encoding='utf-8', newline='') as f:
            f.write(new)
        os.replace(tmp, target)
        shown = ', '.join(added[:6]) + (f' and {len(added) - 6} more' if len(added) > 6 else '')
        return (f'{os.path.basename(target)}: added {len(added)} new setting{"s" if len(added) != 1 else ""} at '
                f'their defaults ({shown})')
    return ''


def main(argv):
    if len(argv) != 3:
        print(__doc__.strip().split('\n\n')[0], file=sys.stderr)
        return 2
    status = merge_file(argv[1], argv[2])
    if status:
        print(status)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
