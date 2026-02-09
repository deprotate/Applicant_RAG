import os

IGNORE_DIRS = {"venv", ".venv", "__pycache__", 'arcived_code', "temp.py", "temp2.py", "temp_for_bro.py"}
OUTPUT_FILE = "result.md"
COMMENT_PREFIX = "#"

file_entries = []  # Для сохранения данных о файлах
tree_structure = {}  # Для построения дерева

def should_ignore(path: str) -> bool:
    return any(part in IGNORE_DIRS for part in path.split(os.sep))

def add_to_tree(path_parts, comment=None):
    current = tree_structure
    for part in path_parts[:-1]:
        current = current.setdefault(part, {})
    filename = path_parts[-1]
    current[filename] = comment or ""

def extract_comment(filepath):
    """Читает файл и возвращает первую строку-комментарий (если есть)."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped.startswith(COMMENT_PREFIX):
                    return stripped
                if stripped:  # если встретили не пустую и не комментарий строку
                    break
    except Exception:
        return None
    return None

def walk_and_collect(root_dir):
    for dirpath, _, filenames in os.walk(root_dir):
        if should_ignore(dirpath):
            continue

        for filename in filenames:
            if filename.endswith(".py"):
                full_path = os.path.join(dirpath, filename)
                rel_path = os.path.relpath(full_path, root_dir)

                # читаем содержимое
                try:
                    with open(full_path, "r", encoding="utf-8") as f:
                        content = f.read()
                except Exception as e:
                    content = f"# Не удалось прочитать файл: {e}"

                # добавляем запись
                file_entries.append((rel_path, content))

                # добавляем в дерево
                parts = rel_path.split(os.sep)
                comment = extract_comment(full_path)
                add_to_tree(parts, comment)

def write_result_md():
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        # Содержимое файлов
        for path, content in file_entries:
            f.write("====\n")
            f.write(f"{path}:\n\n")
            f.write(content + "\n\n")

        # Структура проекта
        f.write("\n\n## 📁 Структура проекта\n\n")
        def render_tree(d, indent=""):
            for i, (key, value) in enumerate(sorted(d.items())):
                is_last = i == len(d) - 1
                connector = "└── " if is_last else "├── "
                comment = f"  {value}" if isinstance(value, str) and value else ""
                f.write(f"{indent}{connector}{key}{comment}\n")
                if isinstance(value, dict):
                    extension = "    " if is_last else "│   "
                    render_tree(value, indent + extension)

        render_tree(tree_structure)

# Использование:
if __name__ == "__main__":
    root = r"C:\Users\Admin\PycharmProjects\Applicant_RAG\src" # или укажи абсолютный путь к корню проекта
    walk_and_collect(root)
    write_result_md()
    print(f"✅ Всё записано в {OUTPUT_FILE}")


