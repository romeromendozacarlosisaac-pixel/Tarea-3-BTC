# Resultados: Volatility

Datos de Binance BTCUSDT.

## Comparación de estrategias (RMSE medio de las 16 configuraciones)
- forwardChaining: 0.1009.
- groupKFold: 0.1648.
- kFold: 0.1443.

Forward Chaining se usa para selección operativa porque entrena solo con el pasado; las demás estrategias son comparadores no causales. Los p-valores BDS no son prueba de independencia cuando superan 0.05; la media es descriptiva.

## Evaluación final por horizonte
- H=7, L=7: RMSE validación 0.0622; hold-out MLP 0.0541, persistencia 0.0351; BDS p=7.377e-51. El MLP no supera persistencia por RMSE.
- H=14, L=7: RMSE validación 0.0858; hold-out MLP 0.0659, persistencia 0.0499; BDS p=1.484e-106. El MLP no supera persistencia por RMSE.
- H=21, L=7: RMSE validación 0.1066; hold-out MLP 0.0864, persistencia 0.0618; BDS p=4.143e-142. El MLP no supera persistencia por RMSE.
- H=28, L=7: RMSE validación 0.1268; hold-out MLP 0.0801, persistencia 0.0707; BDS p=0.000973. El MLP no supera persistencia por RMSE.

## Arquitecturas
La búsqueda representativa reutiliza una topología en todos los pares; no permite concluir que es óptima individualmente. Use --exhaustive para contrastar cambios. Las tablas architecture_effect resumen asociaciones descriptivas de profundidad, ancho y dropout; no son efectos causales.

## Degradación por horizonte (Forward Chaining)
- L=7: H=7: 0.0622, H=14: 0.0858, H=21: 0.1066, H=28: 0.1268.
- L=14: H=7: 0.0657, H=14: 0.0890, H=21: 0.1104, H=28: 0.1311.
- L=21: H=7: 0.0745, H=14: 0.0942, H=21: 0.1150, H=28: 0.1359.
- L=28: H=7: 0.0729, H=14: 0.0946, H=21: 0.1150, H=28: 0.1351.