/**
 * License Page
 * Displays software license information
 */

import React from 'react';
import {
  Box,
  Container,
  Typography,
  Paper,
  Divider,
} from '@mui/material';

const LicensePage: React.FC = () => {
  return (
    <Container maxWidth="md">
      <Paper sx={{ p: 4, my: 4 }}>
        <Typography variant="h3" component="h1" gutterBottom>
          License
        </Typography>
        <Typography variant="body2" color="text.secondary" gutterBottom>
          Last Updated: {new Date().toLocaleDateString()}
        </Typography>

        <Divider sx={{ my: 3 }} />

        <Box sx={{ '& h5': { mt: 3, mb: 2 }, '& p': { mb: 2 } }}>
          <Typography variant="h5" component="h2">
            MIT License
          </Typography>
          <Typography variant="body1">
            Copyright (c) {new Date().getFullYear()} S.A.G.E - Synthetic Audience Generation Engine
          </Typography>

          <Typography variant="body1" sx={{ mt: 2 }}>
            Permission is hereby granted, free of charge, to any person obtaining a copy
            of this software and associated documentation files (the "Software"), to deal
            in the Software without restriction, including without limitation the rights
            to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
            copies of the Software, and to permit persons to whom the Software is
            furnished to do so, subject to the following conditions:
          </Typography>

          <Typography variant="body1" sx={{ mt: 2 }}>
            The above copyright notice and this permission notice shall be included in all
            copies or substantial portions of the Software.
          </Typography>

          <Typography variant="body1" sx={{ mt: 2, fontWeight: 'bold' }}>
            THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
            IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
            FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
            AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
            LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
            OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
            SOFTWARE.
          </Typography>

          <Divider sx={{ my: 3 }} />

          <Typography variant="h5" component="h2">
            Open Source Software
          </Typography>
          <Typography variant="body1">
            S.A.G.E uses various open-source libraries and frameworks. We are grateful to the open-source
            community for their contributions. This application includes software developed by third parties,
            each with their own licenses:
          </Typography>
          <Typography variant="body1" component="ul" sx={{ pl: 4, mt: 1 }}>
            <li>React - MIT License</li>
            <li>Material-UI - MIT License</li>
            <li>TypeScript - Apache License 2.0</li>
            <li>React Query - MIT License</li>
            <li>React Router - MIT License</li>
          </Typography>

          <Typography variant="body1" sx={{ mt: 2 }}>
            For a complete list of dependencies and their licenses, please refer to the package.json file
            in the project repository.
          </Typography>
        </Box>
      </Paper>
    </Container>
  );
};

export default LicensePage;
