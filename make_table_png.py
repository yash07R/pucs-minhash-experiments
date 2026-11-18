import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8.5, 3.5), dpi=300)
ax.axis('off')

columns = ['Dataset', 'L', 'Indexing (ms/vec)', 'Q.Time']
cell_data = [
    ['DeepLab (15k, 1344d)',     '128', '270 ms',  '108 ms'],
    ['DeepLab (15k, 1344d)',     '256', '486 ms',  '200 ms'],
    ['DeepLab (15k, 1344d)',     '512', '893 ms',  '391 ms'],
    ['ChEMBL Bin (180k, 2048d)', '128', '355 ms',  '146 ms'],
    ['ChEMBL Bin (180k, 2048d)', '256', '867 ms',  '329 ms'],
    ['ChEMBL Bin (180k, 2048d)', '512', '1733 ms', '525 ms'],
]

table = ax.table(
    cellText=cell_data,
    colLabels=columns,
    loc='center',
    cellLoc='center'
)

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 1.8)

# Header styling
for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_facecolor('#2A363B')
        cell.get_text().set_color('white')
        cell.get_text().set_weight('bold')
    else:
        # Alternating background colors for rows
        if row <= 3:
            cell.set_facecolor('#F8F9FA' if row % 2 == 1 else '#FFFFFF')
        else:
            cell.set_facecolor('#E9ECEF' if row % 2 == 1 else '#F1F3F5')

plt.tight_layout()
out_path = '/media/8TB-2/sai_pucs/results/indexing_query_table.png'
plt.savefig(out_path, bbox_inches='tight', pad_inches=0.1)
print(f"Table image saved to {out_path}")
