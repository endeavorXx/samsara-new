import os
import re

def fix_file(filepath):
    with open(filepath, 'r') as f:
        content = f.read()

    modified = False

    # 1. Add KafkaOffsetsInitializer to import if missing
    import_line = "from pyflink.datastream.connectors.kafka import FlinkKafkaConsumer, KafkaSink, KafkaRecordSerializationSchema, KafkaSource"
    new_import_line = "from pyflink.datastream.connectors.kafka import FlinkKafkaConsumer, KafkaSink, KafkaRecordSerializationSchema, KafkaSource, KafkaOffsetsInitializer"
    if import_line in content and "KafkaOffsetsInitializer" not in content:
        content = content.replace(import_line, new_import_line)
        modified = True

    # 2. Add set_starting_offsets if missing
    if "set_starting_offsets" not in content:
        pattern = re.compile(r'(\.set_topics\([^)]+\)\\)')
        
        def repl(match):
            return match.group(1) + "\n    .set_starting_offsets(KafkaOffsetsInitializer.earliest())\\"
        
        new_content = pattern.sub(repl, content)
        if new_content != content:
            content = new_content
            modified = True

    # 3. Make group_id unique per query file to prevent offset conflicts
    #    Derive a unique group name from the filename (e.g. stolen_red_cars_naive)
    basename = os.path.splitext(os.path.basename(filepath))[0]  # e.g. "stolen_red_cars_naive"
    unique_group = f"group_{basename}"

    # Replace any existing .set_group_id("...") with one using the unique group
    group_pattern = re.compile(r'\.set_group_id\("([^"]+)"\)')
    match = group_pattern.search(content)
    if match:
        old_group = match.group(1)
        if old_group != unique_group:
            content = group_pattern.sub(f'.set_group_id("{unique_group}")', content)
            modified = True
            print(f"  group_id: '{old_group}' -> '{unique_group}'")

    if modified:
        with open(filepath, 'w') as f:
            f.write(content)
        print(f"Fixed {filepath}")
    else:
        print(f"OK    {filepath}")

# Walk all query directories including aider_queries
dirs_to_walk = [
    'topics/tollbooth/queries',
    'topics/tollbooth/aider_queries',
    'topics/volleyball/queries',
    'topics/volleyball/aider_queries',
    'topics/running_example/queries',
    'topics/running_example/aider_queries',
]

for d in dirs_to_walk:
    if not os.path.exists(d):
        print(f"Skipping {d} (not found)")
        continue
    for root, dirs, files in os.walk(d):
        for file in files:
            if file.endswith('.py') and file != 'llm_call.py':
                fix_file(os.path.join(root, file))

print("\nDone")
