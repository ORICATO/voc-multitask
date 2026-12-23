import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {Workbook, SpreadsheetFile} from '@oai/artifact-tool';

const dir = path.dirname(fileURLToPath(import.meta.url));
const input = JSON.parse((await fs.readFile(path.join(dir, 'sheets.json'), 'utf8')).replace(/^\uFEFF/, ''));
const book = Workbook.create();
const colors = {title: '#183653', header: '#165659', note: '#45647C', line: '#BDDBDA'};
const col = (index) => {
  let value = index + 1, out = '';
  while (value > 0) {
    value--;
    out = String.fromCharCode(65 + value % 26) + out;
    value = Math.floor(value / 26);
  }
  return out;
};
for (const [index, sheet] of input.sheets.entries()) {
  const ws = book.worksheets.add(sheet.name);
  ws.showGridLines = false;
  const last = col(sheet.headers.length);
  const count = sheet.rows.length;
  ws.getRange('A:A').format.columnWidth = 2.8;
  sheet.widths.forEach((width, j) => {const letter = col(j+1);ws.getRange(letter+':'+letter).format.columnWidth = width;});
  for (const [row, value, size, color] of [[2,sheet.title,14,colors.title],[3,sheet.name,10,colors.note],[5,sheet.note,10,colors.note]]) {
    const range = ws.getRange('B'+row+':'+last+row);
    range.merge();
    ws.getRange('B'+row).values = [[value]];
    range.format.font.name = 'Helvetica Neue';
    range.format.font.size = size;
    range.format.font.bold = row===2;
    range.format.font.color = color;
    range.format.rowHeight = row===2 ? 28 : 19;
  }
  ws.getRange('B2:'+last+'2').format.borders.bottom = {style:'thin',color:colors.line};
  ws.getRangeByIndexes(5,1,1,sheet.headers.length).values = [sheet.headers];
  if (count) {
    ws.getRangeByIndexes(6,1,count,sheet.headers.length).values = sheet.rows;
    const tab = ws.tables.add('B6:'+last+(6+count),true,'Results'+(index+1));
    tab.style='TableStyleLight9';
    tab.showBandedRows=true;
    tab.showFilterButton=true;
    const body = ws.getRangeByIndexes(6,1,count,sheet.headers.length);
    body.format.font.name='Helvetica Neue';
    body.format.font.size=10;
    body.format.rowHeight=19;
    if (sheet.name==='专项与过程记录' || sheet.name==='口径与覆盖') {
      body.format.wrapText = true;
      body.format.rowHeight = 46;
    }
    for (const j of (sheet.numeric || [])) {
      ws.getRangeByIndexes(6,j+1,count,1).setNumberFormat('0.0000');
    }
    if (sheet.rankColumn !== undefined) {
      ws.getRangeByIndexes(6,1+sheet.rankColumn,Math.min(3,count),1).format.font.bold=true;
    }
  }
  const header=ws.getRange('B6:'+last+'6');
  header.format.fill=colors.header;
  header.format.font.name='Helvetica Neue';header.format.font.color='#FFFFFF';
  header.format.font.bold=true;header.format.rowHeight=25;
  ws.freezePanes.freezeRows(6);
  console.log(sheet.name, count);
}
book.recalculate();
const inspection = await book.inspect({kind:'region',sheetId:input.sheets[0].name,range:'B6:H9',tableMaxRows:4,tableMaxCols:7});
await fs.writeFile(path.join(dir,'inspection.txt'),inspection.ndjson || JSON.stringify(inspection));
const result=await SpreadsheetFile.exportXlsx(book);
await result.save(path.join(dir,'ranking.xlsx'));
for (const [i,sheet] of input.sheets.entries()) {
  const png = await book.render({sheetName:sheet.name,range:'B6:'+col(Math.min(sheet.headers.length,6))+'10',scale:0.8,format:'png'});
  await fs.writeFile(path.join(dir,'view-'+String(i+1).padStart(2,'0')+'.png'),new Uint8Array(await png.arrayBuffer()));
}
