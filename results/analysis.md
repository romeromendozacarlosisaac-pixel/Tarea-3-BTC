# Resultados: Close

Datos de Binance BTCUSDT.

## Comparación de estrategias (RMSE medio de las 16 configuraciones)
- forwardChaining: 5344.1797.
- groupKFold: 4343.4070.
- kFold: 3562.5733.

Forward Chaining se usa para selección operativa porque entrena solo con el pasado; las demás estrategias son comparadores no causales. Los p-valores BDS no son prueba de independencia cuando superan 0.05; la media es descriptiva.

## Evaluación final por horizonte
- H=7, L=21: RMSE validación 3304.7358; hold-out MLP 14119.9086, persistencia 3771.6149; BDS p=1.502e-193. El MLP no supera persistencia por RMSE.
- H=14, L=14: RMSE validación 4325.2256; hold-out MLP 9139.7868, persistencia 5098.4213; BDS p=5.916e-89. El MLP no supera persistencia por RMSE.
- H=21, L=21: RMSE validación 5563.7651; hold-out MLP 9649.6935, persistencia 6078.6780; BDS p=1.454e-109. El MLP no supera persistencia por RMSE.
- H=28, L=7: RMSE validación 5993.0711; hold-out MLP 7616.3361, persistencia 7009.4657; BDS p=3.381e-65. El MLP no supera persistencia por RMSE.

## Arquitecturas
La búsqueda representativa reutiliza una topología en todos los pares; no permite concluir que es óptima individualmente. Use --exhaustive para contrastar cambios. Las tablas architecture_effect resumen asociaciones descriptivas de profundidad, ancho y dropout; no son efectos causales.

## Degradación por horizonte (Forward Chaining)
- L=7: H=7: 3665.2669, H=14: 4840.4162, H=21: 5629.4939, H=28: 5993.0711.
- L=14: H=7: 3621.4471, H=14: 4325.2256, H=21: 6051.7659, H=28: 7481.2327.
- L=21: H=7: 3304.7358, H=14: 5011.2845, H=21: 5563.7651, H=28: 7434.8356.
- L=28: H=7: 4131.4310, H=14: 4767.2964, H=21: 6435.6256, H=28: 7249.9817.