"""Read editable values in the supplied review workbook without Excel libraries.

Never uses overview/derived formula caches. Editable input cells must contain
literal values, not formulas; save from Excel before importing. This reader
supports the supplied workbook layout, not arbitrary spreadsheet layouts.
"""
from datetime import datetime, timedelta
import posixpath
import re
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import pandas as pd

NS = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
REL = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'


def read_review_workbook(path, data):
    with ZipFile(path) as z:
        workbook = ET.fromstring(z.read('xl/workbook.xml'))
        properties = workbook.find('s:workbookPr', NS)
        epoch1904 = properties is not None and properties.get('date1904', '0') in ['1', 'true']
        epoch = datetime(1904, 1, 1) if epoch1904 else datetime(1899, 12, 30)
        rels = {r.get('Id'): r.get('Target') for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        sheets = {s.get('name'): rels[s.get('{'+REL+'}id')] for s in workbook.findall('s:sheets/s:sheet', NS)}
        strings = []
        if 'xl/sharedStrings.xml' in z.namelist():
            strings = [''.join(node.itertext()) for node in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('s:si', NS)]

        def sheet(name):
            if name not in sheets:
                raise ValueError(f'Workbook must contain sheet {name!r}')
            target = sheets[name]
            target = target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/'+target)
            result = []
            for row in ET.fromstring(z.read(target)).findall('s:sheetData/s:row', NS):
                if int(row.get('r')) < 6:
                    continue
                values = {}
                for cell in row.findall('s:c', NS):
                    col = re.match(r'[A-Z]+', cell.get('r')).group()
                    typ = cell.get('t')
                    v = cell.find('s:v', NS)
                    raw = v.text if v is not None else None
                    if typ == 's':
                        value = strings[int(raw)] if raw is not None else None
                    elif typ == 'inlineStr':
                        value = ''.join(cell.find('s:is', NS).itertext())
                    elif typ == 'b':
                        value = raw == '1'
                    elif typ in ['str', 'd', 'e']:
                        value = raw
                    else:
                        value = float(raw) if raw is not None else None
                    values[col] = (value, cell.find('s:f', NS) is not None)
                if values.get('A', (None,))[0] is not None:
                    result.append(values)
            return result

        def literal(row, col):
            value, formula = row.get(col, (None, False))
            if formula or value is None:
                raise ValueError(f'Editable workbook field {col} must contain a literal value; formulas/missing values are not supported')
            return value

        def date(value):
            if isinstance(value, (float, int)):
                return (epoch+timedelta(days=value)).date().isoformat()
            return pd.Timestamp(value).date().isoformat()

        identity = data.plan.drop_duplicates('lever_id').set_index(['brand', 'buying_scope', 'buying_region', 'media_channel', 'vehicle_id']).lever_id
        plan = []
        for row in sheet('Weekly plan'):
            key = tuple(literal(row, c) for c in ['C', 'D', 'E', 'F', 'G'])
            if key not in identity.index:
                raise ValueError(f'Unknown workbook buying combination {key}')
            plan.append({'week': date(literal(row, 'A')), 'lever_id': identity.loc[key], 'spend_inr': literal(row, 'H')})
        names = ['week', 'brand', 'region', 'role', 'net_realization_inr_per_kg', 'price_index_comp', 'numeric_distribution', 'weighted_distribution', 'consumer_income_index', 'inflation', 'unemployment_rate', 'temperature_c', 'rainfall_mm', 'new_year', 'republic_day', 'valentines_day', 'womens_day', 'independence_day', 'gandhi_jayanti', 'christmas', 'holi', 'dussehra', 'diwali', 'diwali_pre_1wk', 'diwali_pre_2wk', 'diwali_post_1wk']
        features = []
        for row in sheet('Forecast inputs'):
            values = [literal(row, chr(65+i)) for i in range(len(names))]
            values[0] = date(values[0])
            features.append(dict(zip(names, values)))
    return pd.DataFrame(plan), pd.DataFrame(features)
