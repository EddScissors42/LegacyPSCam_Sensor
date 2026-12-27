// Legacy PSCam Sensor source launcher: LPSSkalitz.exe in the project root.
// Opens main.py with a windowless Python (pyw -3, then pythonw), skipping the Microsoft Store stub.
// Rebuild with:  python tools/build_lps_launcher.py
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("Legacy PSCam Sensor")]
[assembly: AssemblyProduct("Legacy PSCam Sensor")]
[assembly: AssemblyDescription("Legacy PSCam Sensor - windowless Python launcher for main.py")]
[assembly: AssemblyFileVersion("1.0.0.0")]
[assembly: AssemblyVersion("1.0.0.0")]

static class LegacyPSCamLauncher
{
    const string Title = "Legacy PSCam Sensor";

    [STAThread]
    static int Main(string[] args)
    {
        string baseDir = AppDomain.CurrentDomain.BaseDirectory;
        string script = Path.Combine(baseDir, "main.py");
        if (!File.Exists(script))
        {
            MessageBox.Show(
                "Could not find main.py next to LPSSkalitz.exe:\n" + script,
                Title,
                MessageBoxButtons.OK,
                MessageBoxIcon.Error
            );
            return 1;
        }

        var extra = new StringBuilder();
        foreach (string arg in args)
        {
            extra.Append(' ').Append(QuoteArg(arg));
        }

        foreach (string[] candidate in PythonCandidates())
        {
            try
            {
                var psi = new ProcessStartInfo(candidate[0], candidate[1] + QuoteArg(script) + extra.ToString())
                {
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    WorkingDirectory = baseDir,
                };
                Process proc = Process.Start(psi);
                if (proc != null)
                {
                    // Hand off lifecycle and single-instance feedback directly to main.py
                    return 0;
                }
            }
            catch (Exception)
            {
                continue; // Try next Python candidate
            }
        }

        MessageBox.Show(
            "Python 3 was not found. Install Python 3 with the project requirements " +
            "(opencv-python, mediapipe, numpy, Pillow, PySide6) and try again.",
            Title,
            MessageBoxButtons.OK,
            MessageBoxIcon.Error
        );
        return 1;
    }

    static string QuoteArg(string arg)
    {
        if (string.IsNullOrEmpty(arg))
            return "\"\"";
        var sb = new StringBuilder();
        sb.Append('"');
        int backslashes = 0;
        foreach (char c in arg)
        {
            if (c == '\\')
            {
                backslashes++;
            }
            else if (c == '"')
            {
                sb.Append('\\', backslashes * 2 + 1);
                sb.Append('"');
                backslashes = 0;
            }
            else
            {
                if (backslashes > 0)
                {
                    sb.Append('\\', backslashes);
                    backslashes = 0;
                }
                sb.Append(c);
            }
        }
        if (backslashes > 0)
            sb.Append('\\', backslashes * 2);
        sb.Append('"');
        return sb.ToString();
    }

    // { executable, arguments before script }
    static IEnumerable<string[]> PythonCandidates()
    {
        foreach (string path in Where("pyw"))
            yield return new[] { path, "-3 " };
        foreach (string path in Where("pythonw"))
        {
            // %LOCALAPPDATA%\Microsoft\WindowsApps\pythonw.exe is the Microsoft Store alias, not a Python
            if (path.IndexOf("\\WindowsApps\\pythonw", StringComparison.OrdinalIgnoreCase) >= 0)
                continue;
            yield return new[] { path, "" };
        }
    }

    static List<string> Where(string name)
    {
        var found = new List<string>();
        try
        {
            var psi = new ProcessStartInfo("where", name)
            {
                UseShellExecute = false,
                RedirectStandardOutput = true,
                CreateNoWindow = true,
            };
            using (Process p = Process.Start(psi))
            {
                string output = p.StandardOutput.ReadToEnd();
                p.WaitForExit(3000);
                foreach (string line in output.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
                {
                    string trimmed = line.Trim();
                    if (File.Exists(trimmed))
                        found.Add(trimmed);
                }
            }
        }
        catch (Exception)
        {
        }
        return found;
    }
}
