# 1. Prediccion de setosa
POST http://localhost:8000/predict
Content-Type: application/json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
HTTP 200
[Asserts]
jsonpath "$.species" == "setosa"

# 2. Prediccion de versicolor
POST http://localhost:8000/predict
Content-Type: application/json
{
  "sepal_length": 6.0,
  "sepal_width": 2.9,
  "petal_length": 4.5,
  "petal_width": 1.5
}
HTTP 200
[Asserts]
jsonpath "$.species" == "versicolor"

# 3. Prediccion de virginica
POST http://localhost:8000/predict
Content-Type: application/json
{
  "sepal_length": 6.7,
  "sepal_width": 3.0,
  "petal_length": 5.2,
  "petal_width": 2.3
}
HTTP 200
[Asserts]
jsonpath "$.species" == "virginica"

# 4. Entrada fuera de rango: sepal_length mayor que 8.0
POST http://localhost:8000/predict
Content-Type: application/json
{
  "sepal_length": 9.5,
  "sepal_width": 3.0,
  "petal_length": 5.2,
  "petal_width": 2.3
}
HTTP 422
[Asserts]
jsonpath "$.detail" exists

# 5. Entrada incompleta: falta petal_width
POST http://localhost:8000/predict
Content-Type: application/json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4
}
HTTP 422
[Asserts]
jsonpath "$.detail" exists
