// Test-only SSR entry point. Loaded by Vite's ssrLoadModule in the Node test
// suite so React components can be rendered to static markup without adding a
// DOM test framework or any new dependency.

import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { api, analyzeFile, analyzeMultiDocument } from '../src/services/api';
import { FindingsList } from '../src/components/FindingsList';
import { Stage5AnalysisPanel } from '../src/components/Stage5AnalysisPanel';
import { MultiDocumentResultView } from '../src/components/MultiDocumentResultView';
import { MultiDocumentUploadView, MultiDocumentAnalyzer } from '../src/components/MultiDocumentAnalyzer';
import { SingleScanResultView } from '../src/components/SingleScanResultView';
import { Alert, LoadingCenter } from '../src/components/UI';
import AnalyzeInput from '../src/pages/AnalyzeInput';

export {
  createElement,
  renderToStaticMarkup,
  api,
  analyzeFile,
  analyzeMultiDocument,
  FindingsList,
  Stage5AnalysisPanel,
  MultiDocumentResultView,
  MultiDocumentUploadView,
  MultiDocumentAnalyzer,
  SingleScanResultView,
  Alert,
  LoadingCenter,
  AnalyzeInput,
};
