import json
import sys

def compare_results(input_file, output_file="results.txt"):
    match = 0
    mismatch = 0
    total = 0
    color_match = 0
    color_mismatch = 0
    empty_match=0
    empty_mismatch = 0
    with open(input_file, "r", encoding="utf-8") as f, open(output_file, "w", encoding="utf-8") as out:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue  # skip empty lines
            
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Line {line_number}: Invalid JSON - {e}")
                continue
            
            result = data.get("Result", "").strip().lower().split()
            result_color = result[0]
            gt_color = data.get("Ground Truth", {}).get("color", "").strip().lower()
          
            if result_color == "no":
                result_color = ""


            if result_color == gt_color:
                if result_color == "":
                    empty_match = empty_match+1
                else:
                    color_match = color_match+1

                match = match+1
                out.write(f"Line {line_number}: Match (Result='{result_color}', GroundTruth='{gt_color}')\n")

            else:
                if result_color == "":
                    empty_mismatch = empty_mismatch+1

                elif result_color == "other" and gt_color!="red":
                    color_match = color_match +1
                else:
                    color_mismatch = color_mismatch+1
                mismatch=mismatch+1

                out.write(f"Line {line_number}: Mismatch (Result='{result_color}', GroundTruth='{gt_color}')\n")

        out.write(f"Match: {match}\n Mismatch: {mismatch}\n color match: {color_match}\n color mismatch: {color_mismatch}\n empty match: {empty_match}\n empty mismatch: {empty_mismatch}")
compare_results(sys.argv[1])
