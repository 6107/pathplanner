# PathPlannerLib-Python

Main repo: https://github.com/mjansen4857/pathplanner

## 2027 pre-release support

This branch targets WPILib / RobotPy **2027.0.0a8** (pre-release) and requires **Python 3.14+**.
Pre-release dependencies must be allowed when installing:

```
pip install --pre -r requirements.txt
pip install --pre -e ".[test]"
```

The public API uses `snake_case` names (e.g. `PathPlannerPath.from_path_file`, `AutoBuilder.configure`).

## Tests

```
python -m pytest tests --cov=pathplannerlib --cov-report=term-missing --cov-report=html
```