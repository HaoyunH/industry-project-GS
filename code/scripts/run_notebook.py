import ast
import base64
from contextlib import redirect_stdout, redirect_stderr
from io import BytesIO, StringIO
import json
from pathlib import Path
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

path = Path('industry project.ipynb')
notebook = json.loads(path.read_text(encoding='utf-8'))
namespace = {'__name__': '__main__'}
outputs = []


def show():
    for number in plt.get_fignums():
        buffer = BytesIO()
        plt.figure(number).savefig(buffer, format='png', bbox_inches='tight')
        outputs.append({'output_type': 'display_data', 'metadata': {},
                        'data': {'image/png': base64.b64encode(buffer.getvalue()).decode()}})
    plt.close('all')


plt.show = show
execution = 0
for index, cell in enumerate(notebook['cells']):
    if cell['cell_type'] != 'code':
        continue
    execution += 1
    outputs = []
    stdout, stderr = StringIO(), StringIO()
    source = ast.parse(''.join(cell['source']))
    value = None
    with redirect_stdout(stdout), redirect_stderr(stderr), warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        if source.body and isinstance(source.body[-1], ast.Expr):
            expression = source.body.pop()
            exec(compile(source, f'cell_{index}', 'exec'), namespace)
            value = eval(compile(ast.Expression(expression.value), f'cell_{index}', 'eval'), namespace)
        else:
            exec(compile(source, f'cell_{index}', 'exec'), namespace)
    if stdout.getvalue():
        outputs.insert(0, {'output_type': 'stream', 'name': 'stdout',
                           'text': stdout.getvalue().splitlines(keepends=True)})
    if value is not None:
        data = {'text/plain': repr(value).splitlines(keepends=True)}
        if hasattr(value, 'to_html'):
            data['text/html'] = value.to_html()
        outputs.append({'output_type': 'execute_result', 'execution_count': execution,
                        'metadata': {}, 'data': data})
    cell['execution_count'] = execution
    cell['outputs'] = outputs
    print(f'Cell {index} passed', flush=True)
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print('All notebook cells executed and outputs refreshed.', flush=True)
