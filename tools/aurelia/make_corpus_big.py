#!/usr/bin/env python3
"""Третий корпус Aurelia: проза (книги Project Gutenberg), 5.8 МБ.

Источник — зеркало big.txt Питера Норвига:
  https://raw.githubusercontent.com/dscape/spell/master/test/resources/big.txt
(6 488 666 байт, ASCII). Состав по порядку: «Приключения Шерлока Холмса»,
«History of the United States», «Manual of Surgery», «Война и мир»; после
маркера конца «Войны и мира» идут списки слов — это не проза, и в
последовательное разбиение 80/10/10 они попали бы в тест, поэтому корпус
обрезается по этому маркеру (включая строку маркера).

Разбиение по позиции даёт: обучение — первые три книги и примерно первые
60% «Войны и мира», проверка и тест — её дальнейшие главы. Скачивание не
входит в скрипт; проверяется контрольная сумма исходного файла.

  curl -sL -o big.txt <ссылка выше>
  python3 tools/aurelia/make_corpus_big.py --input big.txt --out data/prose.txt
"""

import argparse
import hashlib
import sys

SOURCE_SHA256 = "fa066c7d40f0f201ac4144e652aa62430e58a6b3805ec70650f678da5804e87b"
END_MARKER = "END OF THE PROJECT GUTENBERG EBOOK, WAR AND PEACE ***"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.input, "rb") as handle:
        raw = handle.read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SOURCE_SHA256:
        raise SystemExit("контрольная сумма исходного файла %s не совпала с "
                         "ожидаемой %s" % (digest, SOURCE_SHA256))
    text = raw.decode("ascii")
    position = text.find(END_MARKER)
    if position < 0 or text.count(END_MARKER) != 1:
        raise SystemExit("маркер конца «Войны и мира» должен встречаться "
                         "ровно один раз")
    end = text.index("\n", position) + 1
    cut = text[:end].replace("\r\n", "\n")
    with open(args.out, "w", encoding="ascii", newline="\n") as handle:
        handle.write(cut)
    print("%d байт -> %s (отброшено %d байт хвоста)"
          % (len(cut), args.out, len(text) - end), file=sys.stderr)


if __name__ == "__main__":
    main()
