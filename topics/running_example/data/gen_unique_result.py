import csv
import sys

def gen_file(input_file, output_file):
    with open (input_file, "r") as f_in, open(output_file, "w", newline="", encoding="utf-8") as f_out: 
        csvFile = csv.reader(f_in)
        res = []
        found = False
        for line in csvFile:
            if len(line) < 3 or line[2] != "red": #non red cars or empty frames
                found = False
                res.append(["OTHER"])            
            else: #car is red
                if not found: #if it's the first time we find this car
                    line[0] = line[0].upper()
                    line[1] = line[1].upper()
                    line[2] = line[2].upper()
                    res.append(line)
                    found = True
                else:
                    res.append(["OTHER"])

        writer = csv.writer(f_out)
        writer.writerows(res)


gen_file(sys.argv[1], sys.argv[2])


