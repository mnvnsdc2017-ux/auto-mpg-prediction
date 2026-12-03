# Predictor de consumo vehicular (prototipo)

Proyecto final de Inteligencia Artificial Aplicada, Universidad de Lima, 2026-2.

Estima las millas por galón (mpg) de un auto a partir de cilindros, cilindrada, potencia, peso,
aceleración, año del modelo y origen. Usa un Random Forest de 200 árboles entrenado con el dataset
UCI Auto MPG (398 vehículos).

| Archivo | Para qué sirve |
|---|---|
| `mpg.csv` | Dataset (Auto MPG). |
| `train_model.py` | Entrena el Random Forest, imprime R², RMSE y MAE (validación cruzada de 10 folds) y exporta `model.json`. |
| `model.json` | Los 200 árboles exportados, más rangos y métricas. Lo lee la página. |
| `index.html` | Prototipo web. Recorre los árboles en el navegador, no necesita servidor de Python. |
| `flujo_orange.ows` | Flujo de Orange del informe (agrégalo tú). |


1. Instalar dependencias (solo si quieres reentrenar): `pip install pandas scikit-learn`
2. Reentrenar (opcional): `python train_model.py`
3. Abrir el prototipo. El navegador bloquea la lectura de `model.json` desde un archivo suelto,
   así que se sirve la carpeta con:
   python -m http.server 8000
   y se abre `http://localhost:8000` en el navegador.

limitaciones:
- Los datos son de autos de 1970 a 1982, no de Lima ni actuales. El prototipo demuestra el método.
- Las entradas en cc y kg se convierten a pulgadas cúbicas y libras (unidades del dataset).
- El modelo del informe se evaluó en Orange. Este prototipo reproduce un modelo equivalente en
  scikit-learn, así que las métricas pueden diferir ligeramente.

Uso de IA:
El código de `train_model.py` e `index.html` se generó con apoyo de Claude (Anthropic, 2026) y fue
revisado y probado por el autor. La redacción del informe es del autor.

Anthropic. (2026). *Claude Sonnet 5.5* [Modelo de lenguaje de gran tamaño]. https://claude.ai

