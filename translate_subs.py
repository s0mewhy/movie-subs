"""
my environment:
python3 -m venv ./venv/
venv/bin/pip install googletrans

to run:
venv/bin/python3 translate_subs.py /path/to/srt/file

---
todo: 
- rewrite this to be more efficient
- handle translation errors

"""

from googletrans import Translator, constants
from pprint import pprint
from itertools import islice
import asyncio
import os, sys

if len(sys.argv) != 2:
    print(f"Error: Incorrect number of arguments.")
    print(f"Usage:")
    print(f"python3 translate_subs.py /path/to/srt/file")
    print(f"------------------------------------------------")
    exit(1)

    video_path = sys.argv[1].strip().strip('"')

target_lang = "en"
srt_input = sys.argv[1].strip().strip('"')
base_name = os.path.splitext(srt_input)[0]
srt_output = f"{base_name}_{target_lang}.srt"

translator = Translator()
loop = asyncio.new_event_loop()

# google translate api has max limit of 15k characters
n_lines = 500
with open(srt_input,"r") as infile:
    with open(srt_output,"a") as outfile:
        # if the file already exists, truncate it
        outfile.seek(0)
        outfile.truncate()
        # loop thru input file in chunks of n lines, and call translate api
        while True:
            next_chunk = list(islice(infile, n_lines))
            results = loop.run_until_complete(translator.translate(next_chunk))
            for r in results:
                outfile.writelines(r.text + "\n")
            if not next_chunk:
                break
        # process n_lines

print(f"Translation complete!") 
print(f"Output file: {srt_output}")